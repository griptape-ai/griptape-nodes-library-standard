from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import logging
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from griptape.artifacts import AudioArtifact, ImageArtifact, ImageUrlArtifact
from griptape.artifacts.audio_url_artifact import AudioUrlArtifact
from griptape.artifacts.url_artifact import UrlArtifact
from griptape_nodes.exe_types.core_types import BadgeVariantType, NodeError, Parameter, ParameterMode
from griptape_nodes.exe_types.node_types import DataNode
from griptape_nodes.exe_types.param_types.parameter_audio import ParameterAudio
from griptape_nodes.exe_types.param_types.parameter_button import ParameterButton
from griptape_nodes.exe_types.param_types.parameter_image import ParameterImage
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.exe_types.param_types.parameter_video import ParameterVideo
from griptape_nodes.traits.button import Button
from griptape_nodes.traits.options import Options
from griptape_nodes.utils.artifact_normalization import normalize_artifact_input
from PIL import Image

from griptape_nodes_library.assets import (
    ASSET_GROUP_TYPE_AIGC,
    ASSET_GROUP_TYPE_LIVENESS_FACE,
    ASSET_KIND_AUDIO,
    ASSET_KIND_IMAGE,
    ASSET_KIND_VIDEO,
    ASSET_KINDS,
    ASSET_MODERATION_DEFAULT,
    ASSET_MODERATION_SKIP,
    ASSET_PROJECT_DEFAULT,
    create_byok_provider_asset_reference,
    create_provider_asset_reference,
    create_registered_provider_asset_reference,
    get_registered_asset_id,
    reference_type_name_for_kind,
)
from griptape_nodes_library.assets.modelark_library_client import (
    disambiguate_labels,
    fetch_modelark_groups,
    fetch_modelark_library,
    find_label_by_id,
    resolve_picked_label,
    stale_selection_label,
)
from griptape_nodes_library.media import MediaKind, coerce_media_url_or_data_uri
from griptape_nodes_library.proxy.provider_asset_access import (
    API_KEY_NAME,
    ProviderAssetAccess,
    ProviderAssetAccessOutcome,
    check_provider_asset_access,
    resolve_proxy_base,
)
from griptape_nodes_library.proxy.proxy_api_key_providers import BYTEPLUS_MODELARK_ASSETS
from griptape_nodes_library.proxy.proxy_auth_provider_parameter import ProxyAuthProviderParameter
from griptape_nodes_library.utils.secret_utils import get_secret
from griptape_nodes_library.video.seedance_common import (
    PrivateAssetRegistrationMixin,
    normalize_audio_data_uri_subtype,
)

logger = logging.getLogger("griptape_nodes")

__all__ = ["SeedanceHumanReferenceAsset"]

# asset_kind -> (media input parameter name, coercion kind)
_KIND_TO_PARAM: dict[str, tuple[str, MediaKind]] = {
    ASSET_KIND_IMAGE: ("image", "image"),
    ASSET_KIND_VIDEO: ("video", "video"),
    ASSET_KIND_AUDIO: ("audio", "audio"),
}

# Badge shown on asset_kind when the org cannot use the provider-asset feature.
_ACCESS_BADGE_TITLE = "Provider-asset access required"

# BYOK-only params, shown together and only while the customer-account toggle is on.
_BYOK_ONLY_PARAMS = (
    "group",
    "project_name",
    "name",
    "moderation",
    "verify_real_person",
    "asset_id",
    "registration_status",
    "asset_preview",
)

_NEW_VIRTUAL_GROUP_LABEL = "New virtual portrait group"
_MODERATION_CHOICES = [ASSET_MODERATION_DEFAULT, ASSET_MODERATION_SKIP]
# Unconfirmed: no documented BytePlus guide page for real-person verification was found during
# Phase 0; this is the ModelArk console itself, where the QR verification flow lives.
_VERIFY_REAL_PERSON_URL = "https://console.byteplus.com/ark/region:ark+ap-southeast-1/"
# (group_id, group_type) for the sentinel choice: no group, a fresh AIGC one is found-or-created
# at registration time.
_SENTINEL_GROUP = ("", ASSET_GROUP_TYPE_AIGC)
# group_type of a pick the in-memory lookup could not resolve. Distinct from the sentinel's AIGC
# so the run refuses it instead of registering into a fresh virtual group.
_UNRESOLVED_GROUP_TYPE = ""

# ModelArk media limits for BYOK asset registration. Duration isn't checked here: ModelArk
# rejects a bad duration itself, and the proxy already surfaces that rejection as a
# user-actionable `details` message.
_IMAGE_MIN_EDGE_PX = 300
_IMAGE_MAX_EDGE_PX = 6000
_IMAGE_MIN_ASPECT_RATIO = 0.4
_IMAGE_MAX_ASPECT_RATIO = 2.5
_VIDEO_MAX_BYTES = 200 * 1024 * 1024
_AUDIO_MAX_BYTES = 15 * 1024 * 1024
_AUDIO_ALLOWED_SUBTYPES = frozenset({"wav", "mp3"})
_BYTES_PER_MB = 1024 * 1024


def _local_image_size(media_value: str) -> tuple[int, int] | None:
    """(width, height) if `media_value` is a readable local image file or data URI, else None.

    A remote URL is never fetched here -- ModelArk validates it itself at registration time.
    """
    if media_value.startswith("data:image/"):
        _header, separator, encoded = media_value.partition(";base64,")
        if not separator:
            return None
        try:
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
                return image.size
        except Exception:  # noqa: BLE001 - unreadable just means "can't check here"
            return None
    if media_value.startswith(("http://", "https://")):
        return None
    try:
        with Image.open(media_value) as image:
            return image.size
    except Exception:  # noqa: BLE001 - unreadable just means "can't check here"
        return None


def _local_media_byte_size(media_value: str) -> int | None:
    """The byte size of `media_value` if it is a readable local file or data URI, else None."""
    if media_value.startswith("data:"):
        _header, separator, encoded = media_value.partition(";base64,")
        if not separator:
            return None
        return (len(encoded) * 3) // 4
    if media_value.startswith(("http://", "https://")):
        return None
    try:
        return Path(media_value).stat().st_size
    except OSError:
        return None


def _audio_subtype(media_value: str) -> str | None:
    """The audio subtype (e.g. "wav", "mpeg") named by `media_value`'s data URI or file extension."""
    prefix = "data:audio/"
    if media_value.startswith(prefix):
        remainder = media_value[len(prefix) :]
        subtype, _separator, _rest = remainder.partition(";")
        return subtype.lower() or None
    if media_value.startswith(("http://", "https://")):
        return None
    return Path(media_value).suffix.lower().lstrip(".") or None


class SeedanceHumanReferenceAsset(PrivateAssetRegistrationMixin, DataNode):
    """Package media as a private-asset reference for Seedance human-reference inputs.

    Use this node for human-reference inputs (e.g. AIGC virtual-portrait images) that should be
    registered as provider private assets, rather than plugging media directly into a Seedance
    node's reference inputs.

    Choose the asset kind (Image/Video/Audio) and supply the matching media, then connect the
    output into the matching reference input on a Seedance video generation node (Reference
    Images, Reference Videos, or Reference Audio). On the Griptape account the output carries the
    media, and the Seedance node registers it with the provider at generation time.

    On the Griptape account (the customer-account toggle off), access to the provider-asset
    feature is org-gated: if the configured API key cannot use the provider-asset APIs, this node
    shows an error and asks an admin to request access from Foundry.

    Turning on the customer-account toggle exposes the group, project, name, and moderation
    strategy, and running the node registers the media once into the customer's own ModelArk
    account (reusable across generations, browsable/deletable there). The output is then the
    registered `asset://{asset_id}` reference. A re-run with the same media and settings reuses
    that asset instead of registering another; off, the node's params and behaviour are unchanged
    from the Griptape-account path above.

    Inputs:
        - asset_kind (str): "Image", "Video", or "Audio" (default: Image)
        - image/video/audio: The reference media for the selected kind
        - api_key_provider (bool): use the customer's own ModelArk account (default: off)
        - group, project_name, name, moderation: customer-account only

    Outputs:
        - asset_reference: The packaged provider-asset reference
    """

    # Caches the badge the editor shows; process() looks the asset up itself.
    attributes_outside_parameters = frozenset({"_access", "_access_probed", "_group_lookup", "_previous_group_label"})
    API_KEY_NAME = API_KEY_NAME

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.category = "video/seedance"
        self.description = "Package media as a provider private-asset reference for Seedance"

        self.add_parameter(
            ParameterString(
                name="asset_kind",
                default_value=ASSET_KIND_IMAGE,
                tooltip="The kind of reference media to register as a provider private asset",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"display_name": "Asset Kind"},
                traits={Options(choices=ASSET_KINDS)},
            )
        )

        self.add_parameter(
            ParameterImage(
                name="image",
                default_value=None,
                tooltip="Reference image to register as a provider private asset",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"display_name": "Image", "clickable_file_browser": True, "expander": True},
            )
        )

        self.add_parameter(
            ParameterVideo(
                name="video",
                default_value=None,
                tooltip="Reference video to register as a provider private asset",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"display_name": "Video", "clickable_file_browser": True, "expander": True},
            )
        )

        self.add_parameter(
            ParameterAudio(
                name="audio",
                default_value=None,
                tooltip="Reference audio to register as a provider private asset",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"display_name": "Audio", "clickable_file_browser": True, "expander": True},
            )
        )

        # Output type/output_type is swapped per Asset Kind in _update_media_visibility so the
        # connection (and edge color) matches the matching Seedance reference input.
        initial_type = reference_type_name_for_kind(ASSET_KIND_IMAGE)
        self._asset_reference_param = Parameter(
            name="asset_reference",
            type=initial_type,
            output_type=initial_type,
            default_value=None,
            tooltip="The packaged private-asset reference. Connect into a Seedance reference input.",
            allowed_modes={ParameterMode.OUTPUT},
            settable=False,
            ui_options={"display_name": "Asset Reference", "pulse_on_run": True},
        )
        self.add_parameter(self._asset_reference_param)

        self._update_media_visibility()

        # Org-gated feature. The access probe is deliberately NOT run from __init__: construction
        # happens on graph load/add/paste and must stay cheap and non-blocking. Instead it runs
        # lazily the first time the user interacts with the node (after_value_set) to surface an
        # editor badge, and authoritatively at run time (validate_before_node_run).
        self._access: ProviderAssetAccess | None = None
        self._access_probed = False

        self._group_lookup: dict[str, tuple[str, str]] = {_NEW_VIRTUAL_GROUP_LABEL: _SENTINEL_GROUP}
        # The "group" dropdown's own value just before the set now in progress, captured in
        # before_value_set; see resolve_picked_label.
        self._previous_group_label: str | None = None
        self._proxy_base = resolve_proxy_base()
        self._byok = ProxyAuthProviderParameter(node=self, provider_config=BYTEPLUS_MODELARK_ASSETS)
        self._byok.add_parameters()
        self._add_byok_parameters()
        self._add_registration_parameters()
        self._update_byok_visibility()

    def _add_byok_parameters(self) -> None:
        """Add the customer-account-only params, hidden until _update_byok_visibility shows them."""
        self.add_parameter(
            ParameterString(
                name="group",
                default_value=_NEW_VIRTUAL_GROUP_LABEL,
                tooltip="The ModelArk group to register this asset into",
                allowed_modes={ParameterMode.PROPERTY},
                ui_options={"display_name": "Group"},
                traits={
                    Options(choices=[_NEW_VIRTUAL_GROUP_LABEL]),
                    Button(
                        icon="refresh-cw",
                        tooltip="Refresh the list of ModelArk groups",
                        on_click=self._on_groups_refresh_clicked,
                    ),
                },
            )
        )
        # Hidden: the dropdown stores a display label (Options has no separate label/value), so
        # the group_id/group_type ModelArk actually needs are tracked here instead, kept in sync
        # from the dropdown's own after_value_set. They, not the label, are what a saved
        # workflow must reproduce exactly -- a renamed group must not change which one it means.
        self.add_parameter(
            ParameterString(
                name="group_id",
                default_value="",
                tooltip="Internal: the selected ModelArk group's id.",
                allowed_modes={ParameterMode.PROPERTY},
                hide=True,
                hide_property=True,
            )
        )
        self.add_parameter(
            ParameterString(
                name="group_type",
                default_value=ASSET_GROUP_TYPE_AIGC,
                tooltip="Internal: the selected ModelArk group's type.",
                allowed_modes={ParameterMode.PROPERTY},
                hide=True,
                hide_property=True,
            )
        )
        self.add_parameter(
            ParameterString(
                name="project_name",
                default_value=ASSET_PROJECT_DEFAULT,
                tooltip="The ModelArk project to register this asset into",
                allowed_modes={ParameterMode.PROPERTY},
                ui_options={"display_name": "Project"},
            )
        )
        self.add_parameter(
            ParameterString(
                name="name",
                default_value="",
                tooltip="The ModelArk asset name to register this media under",
                allowed_modes={ParameterMode.PROPERTY},
                ui_options={"display_name": "Name"},
            )
        )
        self.add_parameter(
            ParameterString(
                name="moderation",
                default_value=ASSET_MODERATION_DEFAULT,
                tooltip="The ModelArk moderation strategy to register this asset with",
                allowed_modes={ParameterMode.PROPERTY},
                ui_options={"display_name": "Moderation"},
                traits={Options(choices=_MODERATION_CHOICES)},
            )
        )
        self.add_node_element(
            ParameterButton(
                name="verify_real_person",
                label="Verify a real person in ModelArk",
                icon="external-link",
                href=_VERIFY_REAL_PERSON_URL,
            )
        )

    def _add_registration_parameters(self) -> None:
        """Add the BYOK registration outputs and the hidden record of the last registered asset.

        OUTPUT mode is what carries a value set during a run back from a worker, so the record
        survives save/reopen whichever process ran the node.
        """
        self.add_parameter(
            ParameterString(
                name="asset_id",
                default_value="",
                tooltip="The ModelArk id of the asset this node registered in your account.",
                allowed_modes={ParameterMode.OUTPUT},
                ui_options={"display_name": "Asset Id"},
            )
        )
        self.add_parameter(
            ParameterString(
                name="registration_status",
                default_value="",
                tooltip="Where the registered asset stands in your ModelArk account.",
                allowed_modes={ParameterMode.OUTPUT},
                ui_options={"display_name": "ModelArk Status"},
            )
        )
        self.add_parameter(
            ParameterImage(
                name="asset_preview",
                default_value=None,
                tooltip="ModelArk's own copy of the registered image.",
                allowed_modes={ParameterMode.OUTPUT},
                ui_options={"display_name": "ModelArk Preview"},
            )
        )
        for name, tooltip in (
            ("registered_asset_id", "Internal: the ModelArk asset id this node last registered."),
            ("registered_group_id", "Internal: the ModelArk group that asset landed in."),
            ("registered_fingerprint", "Internal: the media and settings that asset was registered with."),
        ):
            self.add_parameter(
                ParameterString(
                    name=name,
                    default_value="",
                    tooltip=tooltip,
                    allowed_modes={ParameterMode.PROPERTY, ParameterMode.OUTPUT},
                    hide=True,
                    hide_property=True,
                )
            )

    def _update_byok_visibility(self) -> None:
        """Show the customer-account-only params only while the toggle is on."""
        if self._byok.is_user_auth_enabled():
            self.show_parameter_by_name(list(_BYOK_ONLY_PARAMS))
        else:
            self.hide_parameter_by_name(list(_BYOK_ONLY_PARAMS))

    def _ensure_access_probed(self) -> ProviderAssetAccess:
        """Probe access once (lazily) and cache it; refresh the badge from the cached result."""
        if self._byok.is_user_auth_enabled():
            return self._byok_access_result()
        if not self._access_probed:
            return self._refresh_access()
        self._apply_access_badge(self._access)
        return self._access  # type: ignore[return-value]

    def _refresh_access(self) -> ProviderAssetAccess:
        """Probe provider-asset access, cache it, refresh the badge, and return the result.

        Never raises: a probe failure is reported as INDETERMINATE and surfaced as a badge rather
        than propagating. Only a confirmed denial (403) shows the error/Foundry badge; an
        indeterminate probe shows a non-blocking warning.
        """
        if self._byok.is_user_auth_enabled():
            return self._byok_access_result()
        access = ProviderAssetAccess(
            outcome=ProviderAssetAccessOutcome.INDETERMINATE,
            detail="Provider-asset access could not be determined.",
        )
        with suppress(Exception):
            access = check_provider_asset_access()
        self._access = access
        self._access_probed = True
        self._apply_access_badge(access)
        return access

    def _byok_access_result(self) -> ProviderAssetAccess:
        """Grant access without probing: the cloud doesn't gate BYOK on the provider-asset flag.

        Leaves the cached probe untouched so turning BYOK off restores the Griptape-account result.
        """
        access = ProviderAssetAccess(outcome=ProviderAssetAccessOutcome.GRANTED, detail="")
        self._apply_access_badge(access)
        return access

    def _apply_access_badge(self, access: ProviderAssetAccess | None) -> None:
        """Reflect the access result as a badge on asset_kind (no-op until a probe has run)."""
        if access is None:
            return
        kind_param = self.get_parameter_by_name("asset_kind")
        if kind_param is None:
            return
        if access.outcome is ProviderAssetAccessOutcome.GRANTED:
            kind_param.clear_badge()
        elif access.outcome is ProviderAssetAccessOutcome.DENIED:
            kind_param.set_badge(variant="error", title=_ACCESS_BADGE_TITLE, message=access.detail)
        else:
            # Indeterminate: real but non-entitlement cause — warn, don't assert no-access.
            kind_param.set_badge(variant="warning", title="Provider-asset access unverified", message=access.detail)

    def before_value_set(self, parameter: Parameter, value: Any) -> Any:
        # Captured here, before the assignment: by the time after_value_set runs, get_parameter_value
        # already returns the *new* value, so this is the only point with access to the old one.
        if parameter.name == "group":
            self._previous_group_label = self.get_parameter_value("group")
        return super().before_value_set(parameter, value)

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        """Toggle the visible media input on kind change; normalize media; publish the output."""
        # Probe access on first interaction (cached) so the editor shows an access badge without
        # paying for a network call at construction time.
        self._ensure_access_probed()

        self._byok.after_value_set(parameter, value)

        if parameter.name == "asset_kind":
            self._update_media_visibility()

        match parameter.name:
            case "image":
                artifact = normalize_artifact_input(value, ImageUrlArtifact, accepted_types=(ImageArtifact,))
                if artifact != value:
                    self.set_parameter_value("image", artifact)
            case "audio":
                artifact = normalize_artifact_input(value, AudioUrlArtifact, accepted_types=(AudioArtifact,))
                if artifact != value:
                    self.set_parameter_value("audio", artifact)
            case "group":
                current = (
                    self.get_parameter_value("group_id") or "",
                    self.get_parameter_value("group_type") or _UNRESOLVED_GROUP_TYPE,
                )
                resolved = resolve_picked_label(
                    self._group_lookup, value, previous_label=self._previous_group_label, current=current
                )
                if resolved is None:
                    # The in-memory lookup is stale (most commonly right after a workflow reopens,
                    # before any refresh) and does not actually know what this label names -- keeping
                    # the previous id would silently register into the wrong group.
                    self.set_parameter_value("group_id", "")
                    self.set_parameter_value("group_type", _UNRESOLVED_GROUP_TYPE)
                    self._set_group_badge("Refresh the list, then choose again.", variant="warning")
                else:
                    # Not cleared here: `_apply_fetched_groups` may have set this badge for its own
                    # reason (a saved group missing from the fetch) immediately before this re-entrant
                    # call, via `_update_option_choices`, and that decision must win.
                    group_id, group_type = resolved
                    self.set_parameter_value("group_id", group_id)
                    self.set_parameter_value("group_type", group_type)
            case "project_name":
                # Groups are scoped to a project, so a different project needs a fresh group list.
                self._refresh_groups()
            case _ if parameter.name == self._byok.parameter_name:
                self._update_byok_visibility()
                # The engine restores a saved value with initial_setup=True, which never calls
                # after_value_set -- so reaching here with a truthy value is always a live toggle-on,
                # never a workflow load replaying an already-on saved value.
                if value:
                    self._refresh_groups()
            case _:
                # The remaining parameters need no handling of their own here.
                pass

        # Recompute the reference output reactively so a downstream node can preview it
        # without first running this node.
        if parameter.name in (
            "asset_kind",
            "image",
            "video",
            "audio",
            "group",
            "project_name",
            "name",
            "moderation",
        ) or (parameter.name == self._byok.parameter_name):
            self._publish_asset_reference()

        return super().after_value_set(parameter, value)

    def validate_before_node_run(self) -> list[Exception] | None:
        """Block the run only on a confirmed no-access (403) result, or a ModelArk media limit.

        An indeterminate probe (auth error, server error, connectivity) is not treated as
        no-access: the run proceeds and the real failure surfaces from the actual API call
        rather than being masked by a misleading "request access" error.
        """
        exceptions = super().validate_before_node_run() or []

        access = self._refresh_access()
        if access.is_denied:
            exceptions.append(ValueError(access.detail))

        if self._byok.is_user_auth_enabled():
            if self.get_parameter_value("group_type") == _UNRESOLVED_GROUP_TYPE:
                msg = (
                    "The selected ModelArk group could not be matched to a group in your account. "
                    "Refresh the group list, then pick the group again."
                )
                exceptions.append(ValueError(msg))
            violation = self._check_media_limits()
            if violation:
                exceptions.append(ValueError(violation))

        return exceptions if exceptions else None

    def _check_media_limits(self) -> str | None:
        """One user-facing violation of ModelArk's media limits for the current media, or None.

        Checked only when the bytes are locally readable (a file path or data URI); a remote URL
        is never read here -- ModelArk validates it itself at registration time.
        """
        kind = self.get_parameter_value("asset_kind") or ASSET_KIND_IMAGE
        param_name, coerce_kind = _KIND_TO_PARAM.get(kind, _KIND_TO_PARAM[ASSET_KIND_IMAGE])
        media = self.get_parameter_value(param_name)
        media_value = coerce_media_url_or_data_uri(media, kind=coerce_kind) if media is not None else None
        if not media_value:
            return None

        # Dict dispatch, matching _KIND_TO_PARAM above: these are plain string constants, not a
        # StrEnum, so match/case would bind each as a capture pattern rather than compare values.
        checkers: dict[str, Callable[[str], str | None]] = {
            ASSET_KIND_IMAGE: self._check_image_limits,
            ASSET_KIND_VIDEO: lambda v: self._check_byte_size_limit(v, max_bytes=_VIDEO_MAX_BYTES, label="video"),
            ASSET_KIND_AUDIO: self._check_audio_limits,
        }
        checker = checkers.get(kind)
        return checker(media_value) if checker else None

    @staticmethod
    def _check_image_limits(media_value: str) -> str | None:
        size = _local_image_size(media_value)
        if size is None:
            return None
        width, height = size
        if not (_IMAGE_MIN_EDGE_PX <= width <= _IMAGE_MAX_EDGE_PX) or not (
            _IMAGE_MIN_EDGE_PX <= height <= _IMAGE_MAX_EDGE_PX
        ):
            return (
                f"ModelArk requires each image edge to be {_IMAGE_MIN_EDGE_PX}-{_IMAGE_MAX_EDGE_PX}px; "
                f"this image is {width}x{height}px."
            )
        aspect_ratio = width / height
        if not (_IMAGE_MIN_ASPECT_RATIO <= aspect_ratio <= _IMAGE_MAX_ASPECT_RATIO):
            return (
                f"ModelArk requires an image aspect ratio between {_IMAGE_MIN_ASPECT_RATIO} and "
                f"{_IMAGE_MAX_ASPECT_RATIO}; this image is {width}x{height}px ({aspect_ratio:.2f})."
            )
        return None

    @staticmethod
    def _check_byte_size_limit(media_value: str, *, max_bytes: int, label: str) -> str | None:
        size_bytes = _local_media_byte_size(media_value)
        if size_bytes is None or size_bytes <= max_bytes:
            return None
        return (
            f"ModelArk allows {label} assets up to {max_bytes // _BYTES_PER_MB} MB; "
            f"this file is {size_bytes // _BYTES_PER_MB} MB."
        )

    @classmethod
    def _check_audio_limits(cls, media_value: str) -> str | None:
        size_violation = cls._check_byte_size_limit(media_value, max_bytes=_AUDIO_MAX_BYTES, label="audio")
        if size_violation:
            return size_violation
        subtype = _audio_subtype(normalize_audio_data_uri_subtype(media_value))
        if subtype is not None and subtype not in _AUDIO_ALLOWED_SUBTYPES:
            return f"ModelArk only accepts wav or mp3 audio assets; this file looks like {subtype}."
        return None

    def _update_media_visibility(self) -> None:
        """Show only the media input matching the selected asset kind and retype the output."""
        kind = self.get_parameter_value("asset_kind") or ASSET_KIND_IMAGE
        visible_param = _KIND_TO_PARAM.get(kind, _KIND_TO_PARAM[ASSET_KIND_IMAGE])[0]
        for param_name in ("image", "video", "audio"):
            if param_name == visible_param:
                self.show_parameter_by_name(param_name)
            else:
                self.hide_parameter_by_name(param_name)

        # Retype the output so the connection (and edge color) matches the receiving
        # Seedance reference input for this kind.
        reference_type = reference_type_name_for_kind(kind)
        self._asset_reference_param.type = reference_type
        self._asset_reference_param.output_type = reference_type

    def _current_media(self) -> tuple[str, str | None]:
        """(asset kind, coerced media value) for the current inputs; the value is None without media."""
        kind = self.get_parameter_value("asset_kind") or ASSET_KIND_IMAGE
        param_name, coerce_kind = _KIND_TO_PARAM.get(kind, _KIND_TO_PARAM[ASSET_KIND_IMAGE])
        media = self.get_parameter_value(param_name)
        media_value = coerce_media_url_or_data_uri(media, kind=coerce_kind) if media is not None else None
        return kind, media_value or None

    def _build_asset_reference(self) -> UrlArtifact | None:
        """Build the reference from the current kind + media inputs (None if no media).

        Under BYOK, once this node has registered the current media and settings, this is the
        registered reference; until then it is the unregistered one `aprocess` registers.
        """
        kind, media_value = self._current_media()
        if not media_value:
            logger.info("%s: no %s media provided; asset_reference is None", self.name, kind)
            return None

        if not self._byok.is_user_auth_enabled():
            return create_provider_asset_reference(value=media_value, asset_kind=kind)

        registered_asset_id = self.get_parameter_value("registered_asset_id")
        if registered_asset_id and self.get_parameter_value("registered_fingerprint") == self._fingerprint(
            kind, media_value
        ):
            return create_registered_provider_asset_reference(registered_asset_id, kind)

        return self._build_byok_reference(kind, media_value)

    def _build_byok_reference(self, kind: str, media_value: str) -> UrlArtifact:
        return create_byok_provider_asset_reference(
            value=media_value,
            asset_kind=kind,
            group_id=self.get_parameter_value("group_id") or None,
            group_type=self.get_parameter_value("group_type") or ASSET_GROUP_TYPE_AIGC,
            asset_name=self.get_parameter_value("name") or None,
            moderation=self.get_parameter_value("moderation") or ASSET_MODERATION_DEFAULT,
            project_name=self._project_name_value(),
        )

    def _fingerprint(self, kind: str, media_value: str) -> str:
        """Digest of everything the BYOK registration payload is built from.

        Any change to these must register a new asset; an unchanged set reuses the last one. The
        account is a digest of the BYOK access key, so the key itself is never stored.
        """
        access_key = get_secret(BYTEPLUS_MODELARK_ASSETS.access_key_name, error_on_missing=False) or ""
        fields = {
            "account": hashlib.sha256(access_key.encode()).hexdigest(),
            "media": media_value,
            "kind": kind,
            "group_id": self.get_parameter_value("group_id") or "",
            "group_type": self.get_parameter_value("group_type") or ASSET_GROUP_TYPE_AIGC,
            "project_name": self._project_name_value(),
            "name": self.get_parameter_value("name") or "",
            "moderation": self.get_parameter_value("moderation") or ASSET_MODERATION_DEFAULT,
        }
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()

    def _project_name_value(self) -> str:
        return self.get_parameter_value("project_name") or ASSET_PROJECT_DEFAULT

    def _publish_asset_reference(self) -> None:
        """Compute and publish the output so connected nodes update without a run."""
        self.publish_update_to_parameter("asset_reference", self._build_asset_reference())

    async def aprocess(self) -> None:
        kind, media_value = self._current_media()
        reference = self._build_asset_reference()
        if media_value is None or reference is None or not self._is_byok_enabled():
            self.parameter_output_values["asset_reference"] = reference
            return

        registered_asset_id = get_registered_asset_id(reference)
        if registered_asset_id:
            group_id = self.get_parameter_value("registered_group_id") or None
            try:
                item = await asyncio.to_thread(self._find_library_item, registered_asset_id, group_id)
            except NodeError as e:
                # Only a listing that answers without this asset proves it is gone.
                self.parameter_output_values["asset_reference"] = reference
                self.parameter_output_values["asset_id"] = registered_asset_id
                self.parameter_output_values["registration_status"] = (
                    f"Already registered in your ModelArk account; its listing is unavailable: {e}"
                )
                return
            if item is not None:
                self.parameter_output_values["asset_reference"] = reference
                self._show_listed_asset(registered_asset_id, item, reused=True)
                return
            # Deleted from ModelArk since it was registered: register the media again.
            self.set_parameter_value("registered_asset_id", "")
            reference = self._build_byok_reference(kind, media_value)

        fingerprint = self._fingerprint(kind, media_value)
        self.publish_update_to_parameter("registration_status", "Registering in your ModelArk account...")
        try:
            active_asset = await self._register_provider_asset(
                reference, asset_kind=kind, label=f"the reference {kind.lower()}"
            )
        except Exception as e:
            self.publish_update_to_parameter("registration_status", f"Registration failed: {e}")
            raise
        finally:
            await self._cleanup_pending_asset_uploads()

        self.set_parameter_value("registered_asset_id", active_asset.asset_id)
        self.set_parameter_value("registered_group_id", active_asset.group_id or "")
        self.set_parameter_value("registered_fingerprint", fingerprint)
        self.parameter_output_values["asset_reference"] = create_registered_provider_asset_reference(
            active_asset.asset_id, kind
        )
        self.parameter_output_values["asset_id"] = active_asset.asset_id
        # The registration itself succeeded, so a listing that can't show it is reported, not raised.
        try:
            item = await asyncio.to_thread(self._find_library_item, active_asset.asset_id, active_asset.group_id)
        except NodeError as e:
            self.parameter_output_values["registration_status"] = (
                f"Registered in your ModelArk account; its listing is unavailable: {e}"
            )
            return
        if item is None:
            self.parameter_output_values["registration_status"] = (
                f"Registered in your ModelArk account; asset {active_asset.asset_id} is not listed in ModelArk yet."
            )
            return
        self._show_listed_asset(active_asset.asset_id, item, reused=False)

    def _show_listed_asset(self, asset_id: str, item: dict[str, Any], *, reused: bool) -> None:
        """Publish the asset id, ModelArk's own status for it, and (for an image) ModelArk's preview."""
        self.parameter_output_values["asset_id"] = asset_id
        action = "Already registered" if reused else "Registered"
        self.parameter_output_values["registration_status"] = (
            f"{action} in your ModelArk account · Status: {item.get('status') or 'Unknown'}"
        )
        preview_url = item.get("preview_url")
        if preview_url and (self.get_parameter_value("asset_kind") or ASSET_KIND_IMAGE) == ASSET_KIND_IMAGE:
            self.parameter_output_values["asset_preview"] = ImageUrlArtifact(value=preview_url)

    def _find_library_item(self, asset_id: str, group_id: str | None) -> dict[str, Any] | None:
        """This asset's ModelArk library listing, or None if the listing does not include it.

        Raises:
            NodeError: If the library could not be listed.
        """
        group_type = self.get_parameter_value("group_type") or ASSET_GROUP_TYPE_AIGC
        page = 1
        while True:
            body, error = fetch_modelark_library(
                project_name=self._project_name_value(), group_type=group_type, group_id=group_id, page=page
            )
            if body is None:
                raise NodeError(error or "The ModelArk asset library could not be read.")
            items = body.get("items") or []
            match = next((item for item in items if item.get("asset_id") == asset_id), None)
            if match is not None:
                return match
            if not items or page * (body.get("page_size") or len(items)) >= (body.get("total") or 0):
                return None
            page += 1

    # --- Host contract for PrivateAssetRegistrationMixin -------------------------------------

    def _is_byok_enabled(self) -> bool:
        return self._byok.is_user_auth_enabled()

    def _log(self, message: str) -> None:
        logger.info(message)

    # --- ModelArk group listing (customer account only) --------------------------------------

    def _group_label(self, item: dict[str, Any]) -> str:
        kind_prefix = "Real person" if item.get("group_type") == ASSET_GROUP_TYPE_LIVENESS_FACE else "Virtual"
        return f"{kind_prefix}: {item.get('name') or item.get('group_id')}"

    def _build_group_choices(self, items: list[dict[str, Any]]) -> tuple[list[str], dict[str, tuple[str, str]]]:
        """Build dropdown choices and a ``{label: (group_id, group_type)}`` lookup."""
        labels, lookup = disambiguate_labels(
            items,
            label_fn=self._group_label,
            id_fn=lambda item: str(item.get("group_id") or ""),
            extra_fn=lambda item: item.get("group_type") or ASSET_GROUP_TYPE_AIGC,
        )
        choices = [_NEW_VIRTUAL_GROUP_LABEL, *labels]
        lookup = {_NEW_VIRTUAL_GROUP_LABEL: _SENTINEL_GROUP, **lookup}
        return choices, lookup

    def _apply_fetched_groups(self, items: list[dict[str, Any]]) -> None:
        """Reconcile a fresh group list against the saved selection and update the dropdown.

        Matches by the saved group_id, not the saved label: the group may have been renamed
        since. If the saved group_id is gone from the fetched list, the selection and hidden ids
        are left alone and flagged -- silently falling back to "New virtual portrait group"
        would register new media into a fresh virtual group instead of the real-person group
        the user actually chose.
        """
        choices, lookup = self._build_group_choices(items)
        saved_group_id = self.get_parameter_value("group_id") or ""
        current_label = self.get_parameter_value("group") or _NEW_VIRTUAL_GROUP_LABEL

        if not saved_group_id:
            default_label = _NEW_VIRTUAL_GROUP_LABEL
            self._clear_group_badge()
        else:
            matching_label = find_label_by_id(lookup, saved_group_id)
            if matching_label is not None:
                default_label = matching_label
                self._clear_group_badge()
            else:
                saved_group_type = self.get_parameter_value("group_type") or ASSET_GROUP_TYPE_AIGC
                stale_label = stale_selection_label(lookup, current_label, saved_group_id)
                choices = [*choices, stale_label]
                lookup[stale_label] = (saved_group_id, saved_group_type)
                default_label = stale_label
                self._set_group_badge("This ModelArk group no longer exists; pick another.")

        self._group_lookup = lookup
        self._update_option_choices("group", choices, default_label)

    def _refresh_groups(self) -> None:
        """GET proxy/v2/assets/groups and apply the result; never raises.

        Synchronous, like the access probe this node already does (check_provider_asset_access):
        a plain blocking call needs no dedicated thread or event loop. A missing credential or a
        failed request shows as a badge on `group`, leaving whatever choices/selection were
        already there untouched -- never as an exception at edit time.
        """
        items, error = fetch_modelark_groups(project_name=self._project_name_value())
        if error is not None:
            self._set_group_badge(error, variant="warning")
            return
        self._apply_fetched_groups(items or [])

    def _on_groups_refresh_clicked(self, _button: Any, _details: Any) -> None:
        self._refresh_groups()

    def _set_group_badge(
        self, message: str, *, variant: BadgeVariantType = "error", title: str = "ModelArk groups"
    ) -> None:
        group_param = self.get_parameter_by_name("group")
        if group_param is not None:
            group_param.set_badge(variant=variant, title=title, message=message)

    def _clear_group_badge(self) -> None:
        group_param = self.get_parameter_by_name("group")
        if group_param is not None:
            group_param.clear_badge()
