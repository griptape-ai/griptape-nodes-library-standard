"""Shared plumbing for the Seedance video generation nodes.

The Seedance 2.0 and 2.5 nodes talk to the same BytePlus endpoints through the same Griptape
Cloud proxy, so everything that is about *the provider* rather than *the model* lives here:
media coercion, audio-subtype normalization, provider response parsing, and the private-asset
(``asset://``) registration flow. What differs per model version — task/input modes, capability
tables, parameter layout, validation — stays in the node modules.

`SeedanceProxyNode` is the shared base class. It carries the private-asset flow because that
flow needs node state (the proxy base URL, the API key, the transient upload parameters it
must tear down), while the stateless helpers are module-level functions.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json as _json
import logging
import re
from abc import ABC
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple
from urllib.parse import urljoin, urlparse
from uuid import uuid4

import httpx
from griptape_nodes.exe_types.core_types import NodeError, Parameter, ParameterMode
from griptape_nodes.exe_types.node_types import BaseNode
from griptape_nodes.exe_types.param_components.artifact_url.public_artifact_url_parameter import (
    PublicArtifactUrlParameter,
)
from griptape_nodes.files.file import File, FileLoadError
from griptape_nodes.retained_mode.events.config_events import GetWorkspaceRequest, GetWorkspaceResultSuccess
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes
from PIL import Image, ImageOps

from griptape_nodes_library.assets import (
    ASSET_GROUP_TYPE_AIGC,
    ASSET_KIND_AUDIO,
    ASSET_KIND_IMAGE,
    ASSET_KIND_VIDEO,
    get_provider_asset_byok,
    get_provider_asset_group,
    get_provider_asset_kind,
    get_provider_asset_moderation,
    get_provider_asset_name,
    get_provider_asset_project,
    get_provider_asset_value,
    get_registered_asset_id,
    is_provider_asset_reference,
)
from griptape_nodes_library.media import (
    coerce_media_url_or_data_uri,
    is_publicly_reachable_url,
    prepare_media_data_uri,
)
from griptape_nodes_library.media.public_urls import adelete_uploaded_artifacts
from griptape_nodes_library.proxy import GriptapeProxyNode
from griptape_nodes_library.proxy.griptape_proxy_node import extract_proxy_error_message, require_proxy_credential
from griptape_nodes_library.proxy.proxy_api_key_providers import BYTEPLUS_MODELARK_ASSETS
from griptape_nodes_library.proxy.proxy_auth_provider_parameter import resolve_auth_info
from griptape_nodes_library.utils.griptape_cloud_headers import build_griptape_cloud_headers_async
from griptape_nodes_library.utils.node_error_utils import (
    FieldValue,
    error_fields,
    error_response,
    request_id_from_headers,
)

logger = logging.getLogger("griptape_nodes")

__all__ = [
    "ASSET_MAX_ATTEMPTS",
    "ASSET_MODERATION",
    "ASSET_POLL_INTERVAL",
    "ASSET_PROVIDER",
    "ASSET_STATUS_ACTIVE",
    "ASSET_STATUS_DELETED",
    "ASSET_STATUS_FAILED",
    "ActiveProviderAsset",
    "AUTO_REGISTER_PARAMETER",
    "AUTO_REGISTER_TOOLTIP",
    "SEEDANCE_AUDIO_SUBTYPE_ALIASES",
    "SEEDANCE_MAX_IMAGE_DIMENSION_PX",
    "PrivateAssetRegistrationMixin",
    "SeedanceProxyNode",
    "coerce_video_url",
    "downscale_oversized_image_data_uri",
    "downscale_oversized_image_file",
    "normalize_audio_data_uri_subtype",
    "parse_provider_response",
    "seedance_error_message",
    "summarize_media_input",
]

# Provider-asset (private asset) registration via the GTC proxy, for the Griptape account and,
# under BYOK, the customer's own ModelArk account.
ASSET_PROVIDER = "byteplus_ark"
ASSET_POLL_INTERVAL = 3  # seconds
ASSET_MAX_ATTEMPTS = 60  # ~3 min cap, independent of the generation timeout
ASSET_STATUS_ACTIVE = "ACTIVE"
ASSET_STATUS_FAILED = "FAILED"
ASSET_STATUS_DELETED = "DELETED"
# Griptape-account moderation: content is already moderated upstream, so provider-side moderation
# is skipped. BYOK registrations send the reference's own moderation strategy instead.
ASSET_MODERATION = {"Strategy": "Skip"}
# BytePlus moderation still rejects some inputs at registration, with a code like
# `InputImageSensitiveContentDetected.PolicyViolation`. The middle word names the media kind.
_MODERATION_CODE = re.compile(r"^Input(Image|Video|Audio)SensitiveContentDetected\b")
_PROVIDER_REQUEST_ID = re.compile(r"\s*Request ID:\s*(\S+?)\.?\s*$", re.IGNORECASE)

# BYOK-only: whether to register a not-yet-registered reference automatically at generation time.
# Hidden and ignored on the Griptape account, where registration always happens per run.
AUTO_REGISTER_PARAMETER = "auto_register"
AUTO_REGISTER_TOOLTIP = (
    "Register a connected private-asset reference that isn't registered yet. Each run adds a new "
    "asset to your ModelArk account. A Seedance Human Reference Asset node with its API Key "
    "Provider on registers once when it runs and outputs a registered reference, as does an "
    "asset picked in the ModelArk Asset Library, so neither needs this."
)

# Artifact type name to wrap each asset kind in when uploading it for a public URL.
_ASSET_KIND_ARTIFACT_TYPES = {
    ASSET_KIND_IMAGE: "ImageUrlArtifact",
    ASSET_KIND_VIDEO: "VideoUrlArtifact",
    ASSET_KIND_AUDIO: "AudioUrlArtifact",
}

# Seedance accepts input images whose width and height are each within [300, 6000] px (per the
# BytePlus docs, all models). Only the 2.5 backend enforces the cap -- it rejects the whole task
# for an oversized image, while the 2.0 backend downscales it silently -- so any image we read
# locally is downscaled to fit before it is sent, matching what 2.0 already does server-side.
SEEDANCE_MAX_IMAGE_DIMENSION_PX = 6000

# Seedance only accepts audio data URIs whose subtype is exactly `wav` or `mp3` (per the BytePlus
# docs). The local File/mimetypes layer emits other subtypes for the same formats (e.g. an .mp3
# resolves to `audio/mpeg`, a .wav to `audio/x-wav`), which Seedance rejects as
# "Invalid base64 audio_url". Map those aliases back to the accepted subtypes before sending.
SEEDANCE_AUDIO_SUBTYPE_ALIASES = {
    "mpeg": "mp3",
    "mp3": "mp3",
    "x-wav": "wav",
    "wave": "wav",
    "vnd.wave": "wav",
    "wav": "wav",
}


def normalize_audio_data_uri_subtype(data_uri: str) -> str:
    """Rewrite an ``data:audio/<subtype>;base64,...`` URI to a Seedance-accepted subtype.

    Returns the URI unchanged if it is not an audio data URI or the subtype has no known alias.
    """
    prefix = "data:audio/"
    if not data_uri.startswith(prefix):
        return data_uri
    remainder = data_uri[len(prefix) :]
    subtype, separator, rest = remainder.partition(";")
    if not separator:
        return data_uri
    normalized_subtype = SEEDANCE_AUDIO_SUBTYPE_ALIASES.get(subtype.lower())
    if normalized_subtype is None or normalized_subtype == subtype:
        return data_uri
    return f"{prefix}{normalized_subtype};{rest}"


class ActiveProviderAsset(NamedTuple):
    """A provider private asset that reached ACTIVE: its asset id and the group it landed in."""

    asset_id: str
    group_id: str | None


class DownscaledImage(NamedTuple):
    """An image data URI downscaled to the provider's dimension cap, with before/after sizes."""

    data_uri: str
    original_size: tuple[int, int]
    new_size: tuple[int, int]


def _downscale_decoded_image(decoded_image: Image.Image) -> DownscaledImage | None:
    """Downscale a decoded image whose width or height exceeds SEEDANCE_MAX_IMAGE_DIMENSION_PX.

    Returns None when the image is within the cap. EXIF orientation is baked in before resizing,
    because the re-encoded copy no longer carries the original's EXIF and would otherwise render
    rotated. PNG stays PNG to preserve alpha; every other format re-encodes as JPEG.
    """
    original_size = decoded_image.size
    if max(original_size) <= SEEDANCE_MAX_IMAGE_DIMENSION_PX:
        return None

    image = ImageOps.exif_transpose(decoded_image)
    width, height = image.size
    scale = SEEDANCE_MAX_IMAGE_DIMENSION_PX / max(width, height)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = image.resize(new_size, Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    if (decoded_image.format or "").upper() == "PNG":
        resized.save(buffer, format="PNG")
        mime = "image/png"
    else:
        if resized.mode not in ("RGB", "L"):
            resized = resized.convert("RGB")
        resized.save(buffer, format="JPEG", quality=92)
        mime = "image/jpeg"

    encoded_output = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return DownscaledImage(
        data_uri=f"data:{mime};base64,{encoded_output}",
        original_size=original_size,
        new_size=new_size,
    )


def downscale_oversized_image_data_uri(data_uri: str) -> DownscaledImage | None:
    """Downscale an image data URI whose width or height exceeds SEEDANCE_MAX_IMAGE_DIMENSION_PX.

    Returns None when no downscale is needed: the image is within the cap, or the payload is not
    an image data URI, or PIL cannot decode the bytes. The unreadable case must pass through
    unchanged rather than fail -- Seedance accepts formats PIL has no codec for (HEIC/HEIF), and
    the provider is the authority on what it can decode.
    """
    header, separator, encoded = data_uri.partition(";base64,")
    if not separator or not header.startswith("data:image/"):
        return None

    # binascii.Error (a ValueError) for malformed base64; UnidentifiedImageError (an OSError) for
    # formats PIL cannot decode, e.g. HEIC; OSError for truncated image data.
    try:
        raw_bytes = base64.b64decode(encoded)
        with Image.open(io.BytesIO(raw_bytes)) as decoded_image:
            return _downscale_decoded_image(decoded_image)
    except (OSError, ValueError):
        return None


def downscale_oversized_image_file(path: str) -> DownscaledImage | None:
    """Downscale an image file whose width or height exceeds SEEDANCE_MAX_IMAGE_DIMENSION_PX.

    Returns None when no downscale is needed or the path is not an image PIL can open. Opening
    reads only the image header, so measuring a file that turns out to be within the cap does not
    read it into memory.
    """
    try:
        with Image.open(path) as decoded_image:
            return _downscale_decoded_image(decoded_image)
    except (OSError, ValueError):
        return None


def coerce_video_url(val: Any) -> str | None:
    """Convert video input to a Seedance-supported public URL or asset ID."""
    if val is None:
        return None

    if isinstance(val, dict):
        value = val.get("value")
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith(("http://", "https://", "asset://")):
                return stripped
        return None

    if isinstance(val, str):
        v = val.strip()
        if not v:
            return None
        return v if v.startswith(("http://", "https://", "asset://")) else None

    try:
        to_dict = getattr(val, "to_dict", None)
        if callable(to_dict):
            serialized = to_dict()
            if isinstance(serialized, dict):
                coerced = coerce_video_url(serialized)
                if coerced:
                    return coerced

        v = getattr(val, "value", None)
        if isinstance(v, str):
            stripped = v.strip()
            if stripped.startswith(("http://", "https://", "asset://")):
                return stripped
    except Exception:  # noqa: S110
        pass

    return None


def parse_provider_response(provider_response: Any) -> dict[str, Any] | None:
    """Parse provider_response if it's a JSON string."""
    if isinstance(provider_response, str):
        try:
            return _json.loads(provider_response)
        except Exception:
            return None
    if isinstance(provider_response, dict):
        return provider_response
    return None


def seedance_error_message(response_json: dict[str, Any]) -> str:
    """Surface the BytePlus error object, which the proxy nests under provider_response."""
    if not response_json:
        return extract_proxy_error_message(response_json)

    parsed_provider_response = parse_provider_response(response_json.get("provider_response"))
    if parsed_provider_response:
        provider_error = parsed_provider_response.get("error")
        if provider_error:
            # The caller attaches the full response, so the code and type stay visible there.
            if isinstance(provider_error, dict):
                return str(provider_error.get("message") or provider_error.get("code") or "")
            return str(provider_error)

    return extract_proxy_error_message(response_json)


def next_reference_number(content_list: list[dict[str, Any]], role: str) -> int:
    """The N that `@Image N` / `@Video N` / `@Audio N` in the prompt resolves to for the next `role` entry.

    Counts the entries already in the payload, not the input list position: an empty or
    unconvertible input adds no entry, so it does not take a number.
    """
    return 1 + sum(1 for entry in content_list if entry.get("role") == role)


def summarize_media_input(val: Any) -> str:
    """Describe a media input's shape for logs without dumping base64 payloads."""
    if val is None:
        return "None"

    if isinstance(val, str):
        return f"str(len={len(val)})"

    if isinstance(val, dict):
        value = val.get("value")
        value_summary = f"str(len={len(value)})" if isinstance(value, str) else type(value).__name__
        return f"dict(type={val.get('type')}, value={value_summary})"

    value_attr = getattr(val, "value", None)
    if isinstance(value_attr, str):
        return f"value=str(len={len(value_attr)})"
    if value_attr is not None:
        return f"value_type={type(value_attr).__name__}"

    return repr(val)


def provider_asset_failure(
    provider_asset_id: str, status: str, status_detail: Any, *, label: str
) -> tuple[str, dict[str, FieldValue]]:
    """The message and fields for a private asset that ended FAILED or DELETED.

    `status_detail.details` is the provider's `{"Code", "Message"}` error object when Griptape
    Cloud passes it on, or a string. A moderation code gets a message that says a different
    input is needed, since running again with the same one fails the same way. `label` names the
    input that was registered (e.g. "reference image 2") so the user knows which one to swap.
    """
    error = details = None
    if isinstance(status_detail, dict):
        error = status_detail.get("error")
        details = status_detail.get("details")
    elif status_detail:
        details = status_detail

    code = request_id = None
    if isinstance(details, dict):
        code = details.get("Code") if isinstance(details.get("Code"), str) else None
        reason = str(details.get("Message") or "")
    else:
        reason = str(details or error or "")
    match = _PROVIDER_REQUEST_ID.search(reason)
    if match:
        request_id = match.group(1)
        reason = reason[: match.start()]
    reason = reason.strip().rstrip(".")
    fields = error_fields(status=status, error_code=code, request_id=request_id)

    moderation = _MODERATION_CODE.match(code or "")
    if moderation:
        kind = moderation.group(1).lower()
        msg = f"The provider's content moderation rejected {label}"
        msg = f"{msg}: {reason}." if reason else f"{msg}."
        msg += f" Running again with the same {kind} will fail the same way; use a different {kind}."
    elif reason or code:
        msg = f"The provider could not register {label} (private asset {provider_asset_id}): {reason or code}."
    else:
        msg = f"Private asset {provider_asset_id} for {label} ended as {status} and the provider gave no reason."
    return msg, fields


class PrivateAssetRegistrationMixin(BaseNode):
    """Registers a provider-asset reference's media as a provider private asset via the GTC proxy.

    Shared by the Seedance generation nodes (registering at generation time) and the Seedance
    Human Reference Asset node (registering once, under BYOK). The host node supplies the proxy
    base URL, the proxy API key secret name, the account choice, and logging, typed below.
    """

    if TYPE_CHECKING:
        _proxy_base: str
        API_KEY_NAME: str

        def _is_byok_enabled(self) -> bool: ...

        def _log(self, message: str) -> None: ...

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        # Transient (helper, scratch parameter name) pairs created while uploading media for
        # a public URL (frame/reference images and private-asset registration); the upload and
        # the scratch parameter are both cleaned up in the subclasses' _process_generation
        # finally blocks so they don't accumulate on the node across runs.
        self._pending_asset_uploads: list[tuple[PublicArtifactUrlParameter, str]] = []
        # The subset of those uploads made only to feed CreateProviderAsset. The payload carries
        # the asset:// ID instead of their URL, so nothing reads them once registration is done.
        self._registration_only_uploads: list[PublicArtifactUrlParameter] = []

    async def _register_provider_asset(self, ref: Any, *, asset_kind: str, label: str) -> ActiveProviderAsset:
        """Register the reference's media as a provider private asset and wait for it to be ACTIVE.

        Obtains a public URL for the media, registers it via the proxy -- under BYOK, with the
        customer's AK/SK in the asset routes' auth header -- and polls until ACTIVE. `label` names
        the input being registered (e.g. "reference image 2") in a failure.
        """
        public_url = await self._resolve_public_url_for_asset(ref, asset_kind=asset_kind)
        api_key = require_proxy_credential(self.API_KEY_NAME, attempted=f"register {self.name}'s asset")
        create_headers = await build_griptape_cloud_headers_async(api_key, attribution=True)
        # Built separately rather than reused: the status poll spends nothing, so it has nothing
        # to attribute. Free to build -- `attribution=False` skips the engine round trip.
        poll_headers = await build_griptape_cloud_headers_async(api_key, attribution=False)
        if self._is_byok_enabled():
            # Asset routes take the customer's AK/SK, not the API key the generation route sends
            # (resolve_auth_info raises with a settings link if either secret is unset).
            asset_auth_info = resolve_auth_info(BYTEPLUS_MODELARK_ASSETS)
            create_headers["X-GTC-PROXY-AUTH-INFO"] = asset_auth_info
            poll_headers["X-GTC-PROXY-AUTH-INFO"] = asset_auth_info

        provider_asset_id = await self._create_provider_asset(ref, public_url, asset_kind, create_headers)
        return await self._poll_provider_asset(provider_asset_id, poll_headers, label=label)

    async def _resolve_public_url_for_asset(self, ref: Any, *, asset_kind: str) -> str:
        """Return a publicly fetchable URL for the reference's media.

        CreateProviderAsset requires a fetchable URL, so data URIs / unresolvable inputs raise.
        """
        media_value = get_provider_asset_value(ref)
        if not media_value:
            msg = "The private-asset reference has no media to register. Connect media to the Seedance Human Reference Asset."
            raise ValueError(msg)

        public_url = await self._resolve_public_url_for_media(
            media_value, artifact_type=_ASSET_KIND_ARTIFACT_TYPES[asset_kind], registration_only=True
        )
        if not is_publicly_reachable_url(public_url):
            msg = (
                f"Could not get a public URL for the {asset_kind} private asset. "
                "Provider asset registration requires a publicly fetchable URL (data URIs are not supported)."
            )
            raise RuntimeError(msg)
        return public_url

    def _local_path_for_static_server_url(self, url: str) -> str | None:
        """Map one of our own static-server URLs back to the file on disk, or None if it isn't one.

        Mirrors StaticServerFileDriver._resolve_to_local_path, which does the same thing for the
        `localhost` spelling only: take the path after `/workspace/` and anchor it to the workspace
        directory. Query parameters are stripped because the static server appends a cachebuster.

        Returns None unless the result is a file on this machine, so a static server running on a
        different host degrades to base64 rather than uploading whatever the path happens to hit.
        """
        path = urlparse(url.split("?", maxsplit=1)[0]).path
        if "/workspace/" not in path:
            return None
        workspace_relative = path.split("/workspace/", 1)[1]
        if not workspace_relative:
            return None
        # A request, not GriptapeNodes.ConfigManager(), so this resolves correctly from a worker process.
        workspace_result = GriptapeNodes.handle_request(GetWorkspaceRequest(broadcast_result=False))
        if not isinstance(workspace_result, GetWorkspaceResultSuccess):
            return None
        candidate = Path(workspace_result.workspace_path) / workspace_relative
        return str(candidate) if candidate.is_file() else None

    async def _resolve_public_url_for_media(
        self, media_value: Any, *, artifact_type: str, registration_only: bool = False
    ) -> str:
        """Upload media to GTC static storage through a transient parameter and return its URL.

        A URL the provider can already fetch passes through untouched, per
        is_publicly_reachable_url. The static server's own address does not qualify, whether it is
        spelled localhost, a loopback or LAN IP, or a container name, so it uploads like any local
        path. PublicArtifactUrlParameter binds to a named parameter, so a hidden scratch parameter
        is created per call and torn down together with the upload by _cleanup_pending_asset_uploads.

        `registration_only` marks an upload whose URL only feeds CreateProviderAsset and never
        reaches the generation payload, so cleanup deletes it even when it keeps the others.

        Raises if the upload did not happen, rather than returning a URL the provider cannot fetch.
        Callers that can inline instead catch this and fall back to base64; the private-asset path,
        which has no fallback, surfaces it.
        """
        # Media reaches this node as a URL string, an artifact, or a serialized artifact dict, and
        # any of the three can already carry a public URL that needs no upload.
        if isinstance(media_value, dict):
            url = media_value.get("value")
        else:
            url = getattr(media_value, "value", media_value)
        if not isinstance(url, str) or not url:
            msg = f"Could not get a public URL for a {type(media_value).__name__} value: it has no media path or URL."
            raise ValueError(msg)
        if is_publicly_reachable_url(url):
            return url

        # A URL naming our own static server is uploaded by nobody as it stands: the engine's
        # StaticServerFileDriver only recognizes one spelled `localhost`
        # (static_server_file_driver.py:42), and PublicArtifactUrlParameter only uploads a value
        # that is not an http(s) URL at all. Handing over the file it resolves to is what gets it
        # uploaded rather than inlined, which is the whole point of this path for a static server
        # reached by LAN IP or container name. Falls back to the URL when it resolves to nothing on
        # this machine -- the file may well live on another host -- and the guard below catches it.
        upload_value = self._local_path_for_static_server_url(url) or url

        # Adding this scratch parameter during aprocess trips the strict-mode
        # "parameter-mutation-during-aprocess" warning. That is expected and harmless here: the
        # parameter is a transient, worker-local helper that only exists to feed the upload
        # (PublicArtifactUrlParameter reads its value locally) and is removed before the run ends,
        # so there is nothing for the orchestrator to stay in sync with.
        scratch_name = f"_asset_upload_{uuid4().hex}"
        helper = PublicArtifactUrlParameter(
            node=self,
            artifact_url_parameter=Parameter(
                name=scratch_name,
                input_types=[artifact_type],
                type=artifact_type,
                default_value="",
                tooltip="",
                allowed_modes={ParameterMode.PROPERTY},
                hide=True,
                hide_property=True,
            ),
        )
        helper.add_input_parameters()
        self._pending_asset_uploads.append((helper, scratch_name))
        if registration_only:
            self._registration_only_uploads.append(helper)
        self.set_parameter_value(scratch_name, upload_value)

        public_url = await helper.aget_public_url_for_parameter()

        # The engine's upload opens with its own "is this already public?" test, and in
        # engine 0.96.0 that test is the weak substring form this module no longer uses
        # (public_artifact_url_parameter.py:172). So for a URL it considers public but we do not --
        # a LAN IP, a container name, plain http on a non-routable host -- it returns the value
        # unchanged and uploads nothing, and the truthy return would otherwise read as success.
        # gtc_file_path is the engine's own record of having uploaded (delete_uploaded_artifact
        # keys off it), and it stays None on that pass-through, so it is what distinguishes the two.
        if helper.gtc_file_path is None:
            msg = (
                f"{url} was not uploaded. The engine treated it as already public "
                "and returned it unchanged, but the provider cannot fetch it."
            )
            raise RuntimeError(msg)

        return public_url

    def _create_provider_asset_payload(self, ref: Any, public_url: str, asset_kind: str) -> dict[str, Any]:
        """The POST proxy/v2/assets body, per the account this registration uses.

        `group_type`/`group_id`/`name`/`project_name` are top-level body fields, not inside
        `provider_body` -- `provider_body` only ever carries `asset_type` and `moderation`, and
        the cloud's `provider_body` allowlist silently drops any other key it is given. The
        Griptape-account shape is unchanged from before BYOK existed (AIGC, moderation Skip, no
        top-level extras at all: the cloud 400s on `group_id`/`project_name` without BYOK). BYOK
        sends the reference's own group/name/moderation/project instead.
        """
        if not self._is_byok_enabled():
            return {
                "url": public_url,
                "provider": ASSET_PROVIDER,
                "provider_body": {"asset_type": asset_kind, "moderation": ASSET_MODERATION},
            }

        group_id, group_type = get_provider_asset_group(ref)
        payload: dict[str, Any] = {
            "url": public_url,
            "provider": ASSET_PROVIDER,
            "provider_body": {
                "asset_type": asset_kind,
                "moderation": {"Strategy": get_provider_asset_moderation(ref)},
            },
            "group_type": group_type or ASSET_GROUP_TYPE_AIGC,
            "project_name": get_provider_asset_project(ref),
        }
        if group_id:
            payload["group_id"] = group_id
        asset_name = get_provider_asset_name(ref)
        if asset_name:
            payload["name"] = asset_name
        return payload

    async def _create_provider_asset(self, ref: Any, public_url: str, asset_kind: str, headers: dict[str, str]) -> str:
        """POST proxy/v2/assets; return the provider asset id to poll to ACTIVE.

        Args:
            ref: The private-asset reference being registered. Under BYOK its group/name/
                moderation/project ride along in the payload; the Griptape-account path keeps its
                fixed shape (AIGC, moderation Skip) unchanged.
            public_url: Publicly fetchable URL the provider will pull the media from.
            asset_kind: The provider's asset type for the reference being registered.
            headers: Headers for the registering POST -- attributed; this is the billable call.
        """
        create_url = urljoin(self._proxy_base, "assets")
        payload = self._create_provider_asset_payload(ref, public_url, asset_kind)
        self._log(f"{self.name} registering {asset_kind} private asset via {create_url}")
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(create_url, json=payload, headers=headers, timeout=60)
                response.raise_for_status()
                response_json = response.json()
        except httpx.HTTPStatusError as e:
            body = GriptapeProxyNode._json_or_none(e.response)
            reason = seedance_error_message(body) if isinstance(body, dict) else e.response.text.strip()
            msg = f"Could not register the {asset_kind} private asset"
            msg = f"{msg}: {reason}" if reason else f"{msg}. Griptape Cloud refused the request."
            raise NodeError(
                msg,
                fields=error_fields(
                    status_code=e.response.status_code, request_id=request_id_from_headers(e.response.headers)
                ),
                response=error_response(body),
            ) from e
        except Exception as e:
            msg = f"Could not reach Griptape Cloud to register the {asset_kind} private asset: {e}"
            raise RuntimeError(msg) from e

        provider_asset_id = response_json.get("provider_asset_id")
        if not provider_asset_id:
            msg = f"Griptape Cloud registered the {asset_kind} private asset but returned no provider_asset_id."
            raise NodeError(msg, response=error_response(response_json))
        return str(provider_asset_id)

    async def _poll_provider_asset(
        self, provider_asset_id: str, headers: dict[str, str], *, label: str
    ) -> ActiveProviderAsset:
        """Poll GET proxy/v2/assets/<id> until ACTIVE; return the asset id and its group.

        Transient errors (a network blip, a 5xx, or the eventual-consistency 404 right after the
        asset id is minted) are logged and retried until attempts are exhausted, mirroring the
        base class's generation poll. Only a terminal status (FAILED/DELETED) fails immediately.

        Args:
            provider_asset_id: The provider asset id returned by the registering POST.
            headers: HTTP headers including Authorization, built with `attribution=False` --
                these GETs cost nothing, and the POST that preceded them already attributed
                the registration.
            label: The input being registered (e.g. "reference image 2"), named in a failure.
        """
        get_url = urljoin(self._proxy_base, f"assets/{provider_asset_id}")
        async with httpx.AsyncClient() as client:
            for attempt in range(ASSET_MAX_ATTEMPTS):
                try:
                    response = await client.get(get_url, headers=headers, timeout=60)
                    response.raise_for_status()
                    result_json = response.json()
                except Exception as e:
                    # Transient — log and retry rather than aborting an otherwise-successful run.
                    self._log(
                        f"{self.name} error polling private asset {provider_asset_id} (attempt {attempt + 1}): {e}"
                    )
                    await asyncio.sleep(ASSET_POLL_INTERVAL)
                    continue

                status = result_json.get("status", "unknown")
                self._log(f"{self.name} private asset {provider_asset_id} status: {status} (attempt {attempt + 1})")

                if status == ASSET_STATUS_ACTIVE:
                    asset_id = result_json.get("asset_id")
                    if not asset_id:
                        msg = f"Private asset {provider_asset_id} is ACTIVE but Griptape Cloud returned no asset_id."
                        raise NodeError(msg, fields=error_fields(status=status), response=error_response(result_json))
                    group_id = result_json.get("group_id")
                    return ActiveProviderAsset(asset_id=str(asset_id), group_id=str(group_id) if group_id else None)

                if status in (ASSET_STATUS_FAILED, ASSET_STATUS_DELETED):
                    msg, fields = provider_asset_failure(
                        provider_asset_id, status, result_json.get("status_detail"), label=label
                    )
                    raise NodeError(msg, fields=fields, response=error_response(result_json))

                await asyncio.sleep(ASSET_POLL_INTERVAL)

        msg = (
            f"Private asset {provider_asset_id} did not become ACTIVE within "
            f"{ASSET_MAX_ATTEMPTS * ASSET_POLL_INTERVAL} seconds."
        )
        raise RuntimeError(msg)

    async def _cleanup_pending_asset_uploads(
        self, extra_helpers: Iterable[PublicArtifactUrlParameter] = (), *, keep_uploads: bool = False
    ) -> None:
        """Delete the transient uploads and scratch parameters minted during a run.

        With `keep_uploads`, the uploads whose URLs went into the generation payload stay in the
        bucket. Registration-only uploads and `extra_helpers` are still deleted, and the scratch
        parameters are still removed. Seedance 2.5 needs this after a Draft: its Final carries only
        the Draft's task ID, and the provider can fetch the Draft's reference URLs again when it
        renders the Final.

        Provider assets are reclaimed by the backend: a submitted generation deletes its linked
        assets on terminal state, and assets we register but never submit (e.g. a build failure
        after registration) are reclaimed by the backend's orphan sweeper. The transient GTC
        static-storage upload made to feed CreateProviderAsset is ours to clean up, along with the
        scratch parameter created to perform the upload (its name is unique per call, so leaving it
        would accumulate parameters on the node). `extra_helpers` are deleted in the same concurrent
        pass, after the scratch parameters are gone.
        """
        pending = self._pending_asset_uploads
        registration_only = self._registration_only_uploads
        self._pending_asset_uploads = []
        self._registration_only_uploads = []
        # Scratch parameters go first, because a second cancel can cut the awaited deletes short.
        for _, scratch_name in pending:
            with suppress(Exception):
                self.remove_parameter_element_by_name(scratch_name)
            # Removing the parameter leaves its value behind, which the next run would replay.
            self.parameter_values.pop(scratch_name, None)
        helpers = [helper for helper, _ in pending]
        if keep_uploads:
            helpers = [helper for helper in helpers if any(helper is kept for kept in registration_only)]
        await adelete_uploaded_artifacts([*helpers, *extra_helpers], node_name=self.name)


class SeedanceProxyNode(PrivateAssetRegistrationMixin, GriptapeProxyNode, ABC):
    """Base class for Seedance video generation nodes.

    Provides the media preparation and private-asset registration that every Seedance node
    needs; subclasses own their parameters, validation, and payload shape.
    """

    # --- Media preparation ------------------------------------------------------------------

    async def _prepare_frame_url_async(self, frame_input: Any, *, frame_label: str) -> str | None:
        """Convert frame input to a usable URL."""
        if not frame_input:
            self._log(f"{self.name} {frame_label} not provided")
            return None

        frame_url = coerce_media_url_or_data_uri(frame_input, kind="image")
        if not frame_url:
            self._log(
                f"{self.name} {frame_label} could not be converted to an image URL or data URI. "
                f"input_type={type(frame_input).__name__}, "
                f"input_module={type(frame_input).__module__}, "
                f"input_summary={summarize_media_input(frame_input)}"
            )
            return None

        # An image over the provider's dimension cap fails no matter how it is delivered, so one
        # that names a local file is measured (a header read, never a full read into memory) and
        # downscaled + inlined when oversized, instead of being uploaded at full size. Public URLs
        # are exempt: they are never read locally, and the provider reports on them itself.
        if not is_publicly_reachable_url(frame_url):
            downscaled_uri = self._downscale_local_image_if_oversized(frame_url, label=frame_label)
            if downscaled_uri:
                return downscaled_uri

        public_url = await self._upload_image_to_public_url(frame_url)
        if public_url:
            self._log(f"{self.name} {frame_label} prepared as public URL")
            return public_url

        # Tier 2: the base64 data URI this path always sent, via the same helper every other image
        # input in this library uses.
        data_uri = await prepare_media_data_uri(
            frame_input, kind="image", node_name=self.name, fallback_mime="image/jpeg"
        )
        if not data_uri:
            self._log(f"{self.name} {frame_label} failed to load from {frame_url}")
            return None

        # These bytes are already in memory and destined for the request body, so cap them here
        # too: inputs that carry raw bytes or resolve through engine macros never reach the local
        # file measure above.
        downscaled = downscale_oversized_image_data_uri(data_uri)
        if downscaled is not None:
            self._log_image_downscale(frame_label, downscaled)
            return downscaled.data_uri

        self._log(f"{self.name} {frame_label} prepared as inline data URI")
        return data_uri

    def _downscale_local_image_if_oversized(self, image_url: str, *, label: str) -> str | None:
        """Return a downscaled data URI for a local image that exceeds the provider's dimension cap.

        Returns None when the image is within limits, or when the value does not resolve to a file
        on this machine (a data URI, an engine macro path, a remote URL) -- those cases are capped
        where their bytes are materialized, or reported on by the provider.
        """
        if image_url.startswith("data:"):
            return None

        if image_url.startswith(("http://", "https://")):
            local_path = self._local_path_for_static_server_url(image_url)
        else:
            local_path = image_url
        if not local_path:
            return None

        downscaled = downscale_oversized_image_file(local_path)
        if downscaled is None:
            return None

        self._log_image_downscale(label, downscaled)
        return downscaled.data_uri

    def _log_image_downscale(self, label: str, downscaled: DownscaledImage) -> None:
        original_w, original_h = downscaled.original_size
        new_w, new_h = downscaled.new_size
        self._log(
            f"{self.name} {label} is {original_w}x{original_h}px, over Seedance's "
            f"{SEEDANCE_MAX_IMAGE_DIMENSION_PX}px limit; downscaled to {new_w}x{new_h}px"
        )

    async def _upload_image_to_public_url(self, image_value: str) -> str | None:
        """Upload an image that names a file and return its public URL, or None to inline it instead.

        Mirrors PublicVideoUrlMixin._upload_video_to_public_url. Seedance rejects oversized JSON
        bodies and a handful of base64 reference images is enough to get there, so an image that
        merely *names* a file is uploaded rather than read into the request body; a URL the provider
        can already fetch passes through untouched.

        An image that already carries its bytes is left to the caller's data-URI fallback: uploading
        one keys the stored object by a slice of its own base64 payload, with no extension for the
        presigned URL's content type to be guessed from. That is fixed by
        griptape-nodes-engine#5332, which no released engine carries yet.
        """
        if image_value.startswith("data:"):
            return None

        try:
            return await self._resolve_public_url_for_media(
                image_value, artifact_type=_ASSET_KIND_ARTIFACT_TYPES[ASSET_KIND_IMAGE]
            )
        except Exception as e:  # noqa: BLE001 - any upload failure degrades to base64
            logger.warning("%s: public-URL upload failed, falling back to base64: %s", self.name, e)
            return None

    async def _prepare_audio_url_async(self, audio_input: Any, *, audio_label: str) -> str | None:
        """Convert audio input to a Seedance-accepted URL or data URI."""
        if not audio_input:
            self._log(f"{self.name} {audio_label} not provided")
            return None

        audio_url = coerce_media_url_or_data_uri(audio_input, kind="audio")
        if not audio_url:
            self._log(
                f"{self.name} {audio_label} could not be converted to an audio URL or data URI. "
                f"input_type={type(audio_input).__name__}, "
                f"input_module={type(audio_input).__module__}, "
                f"input_summary={summarize_media_input(audio_input)}"
            )
            return None

        if audio_url.startswith(("data:audio/", "http://", "https://", "asset://")):
            self._log(f"{self.name} {audio_label} prepared as direct audio URL/data URI")
            return normalize_audio_data_uri_subtype(audio_url)

        try:
            data_uri = await File(audio_url).aread_data_uri(fallback_mime="audio/wav")
            self._log(f"{self.name} {audio_label} loaded from file into data URI")
            return normalize_audio_data_uri_subtype(data_uri)
        except FileLoadError as e:
            self._log(f"{self.name} {audio_label} failed to load from {audio_url}: {e}")
            return None

    # --- Provider private-asset registration (Griptape account or BYOK) ---------------------

    def _is_byok_enabled(self) -> bool:
        """Whether the node is configured to use the customer's own key (BYOK) instead of Griptape auth."""
        return bool(self._api_key_provider and self._api_key_provider.is_user_auth_enabled())

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        super().after_value_set(parameter, value)
        if self._api_key_provider and parameter.name == self._api_key_provider.parameter_name:
            self._update_auto_register_visibility()

    def _update_auto_register_visibility(self) -> None:
        """Show `auto_register` only while the customer-account toggle is on.

        Hidden state round-trips through the parameter's own ui_options on save/load, the same as
        every other BYOK-only parameter, so no load-time hook is needed here.
        """
        if self._is_byok_enabled():
            self.show_parameter_by_name(AUTO_REGISTER_PARAMETER)
        else:
            self.hide_parameter_by_name(AUTO_REGISTER_PARAMETER)

    def _iter_reference_asset_checks(self, params: dict[str, Any]) -> list[tuple[Any, str]]:  # noqa: ARG002
        """List (reference value, expected kind) pairs across this node's reference inputs.

        Each subclass overrides this for its own reference-parameter layout.
        """
        raise NotImplementedError

    def _validate_auto_register(self, params: dict[str, Any]) -> None:
        """Under BYOK with auto_register off, refuse a reference that still needs registering.

        A reference already carrying a registered asset id needs no registration and is let
        through either way; registration itself works on either account.
        """
        if not self._is_byok_enabled() or self.get_parameter_value(AUTO_REGISTER_PARAMETER):
            return
        for value, _expected_kind in self._iter_reference_asset_checks(params):
            if is_provider_asset_reference(value) and not get_registered_asset_id(value):
                msg = (
                    "This reference isn't registered in your ModelArk account, and Auto-Register "
                    "References is off. Turn on the Seedance Human Reference Asset node's API Key "
                    "Provider so it registers the media when it runs, pick an already-registered "
                    "asset in the ModelArk Asset Library, or turn on Auto-Register References."
                )
                raise ValueError(msg)

    def _validate_byok_asset_credential(self, params: dict[str, Any]) -> None:
        """Under BYOK, resolve the asset-routes credential before a run that will register one.

        `_append_private_asset` resolves this same credential lazily, mid-run; checking it here
        instead raises before the run starts, naming the missing secret and where to set it.
        """
        if not self._is_byok_enabled() or not self.get_parameter_value(AUTO_REGISTER_PARAMETER):
            return
        needs_registration = any(
            is_provider_asset_reference(value) and not get_registered_asset_id(value)
            for value, _expected_kind in self._iter_reference_asset_checks(params)
        )
        if needs_registration:
            resolve_auth_info(BYTEPLUS_MODELARK_ASSETS)

    def _validate_private_asset_account(self, params: dict[str, Any]) -> None:
        """Raise if a reference's account doesn't match this node's.

        A private asset is registered into whichever account built the reference (the Seedance
        Human Reference Asset's own customer-account toggle), so that must match this node's --
        registering into one account and generating against the other would never resolve.
        Real-person (LivenessFace) references only exist on the customer account, so this same
        check refuses one on the Griptape account.
        """
        node_is_byok = self._is_byok_enabled()
        for value, _ in self._iter_reference_asset_checks(params):
            if not is_provider_asset_reference(value):
                continue
            reference_is_byok = get_provider_asset_byok(value)
            if reference_is_byok != node_is_byok:
                # Not named here: a mismatched reference can come from either the Seedance Human
                # Reference Asset node (its own toggle) or the ModelArk Asset Library node (always
                # customer-account, no toggle at all), and only this node's own toggle is always
                # the one that can actually be changed to fix it.
                msg = (
                    f"The private-asset reference uses the {'customer' if reference_is_byok else 'Griptape'} "
                    f"account, but this node is set to the {'customer' if node_is_byok else 'Griptape'} account. "
                    "Turn this node's API Key Provider to match the reference's account, or connect a "
                    "reference built for this node's account instead."
                )
                raise ValueError(msg)

    async def _append_private_asset(self, ref: Any, *, expected_kind: str, label: str) -> str:
        """Resolve a private-asset reference to an `asset://{asset_id}` URL.

        Cross-checks the reference kind against the receiving input. A reference that already
        names an existing asset (the registered variant, e.g. from a library/browser node) skips
        registration entirely. Otherwise this obtains a public URL for the media, registers it as
        a provider private asset via the proxy -- under BYOK, with the customer's AK/SK in the
        asset routes' auth header -- and polls until ACTIVE.
        """
        actual_kind = get_provider_asset_kind(ref)
        if actual_kind != expected_kind:
            msg = (
                f"'{label}' received a {actual_kind or 'unknown'} private-asset reference, "
                f"but this input requires a {expected_kind} reference. "
                f"Set the Seedance Human Reference Asset's Asset Kind to {expected_kind}."
            )
            raise ValueError(msg)

        registered_asset_id = get_registered_asset_id(ref)
        if registered_asset_id:
            return f"asset://{registered_asset_id}"

        active_asset = await self._register_provider_asset(ref, asset_kind=expected_kind, label=label)
        return f"asset://{active_asset.asset_id}"

    # --- Provider error reporting ------------------------------------------------------------

    def _extract_error_message(self, response_json: dict[str, Any]) -> str:
        return seedance_error_message(response_json)
