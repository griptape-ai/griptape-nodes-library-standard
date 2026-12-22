from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from contextlib import suppress
from contextvars import ContextVar
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin, urlparse, urlsplit

import httpx
from griptape_nodes.exe_types.core_types import NodeError, Parameter, ParameterGroup, ParameterMode
from griptape_nodes.exe_types.node_types import SuccessFailureNode
from griptape_nodes.exe_types.param_components.model_access_component import ModelAccessComponent
from griptape_nodes.exe_types.param_components.project_file_parameter import ProjectFileParameter
from griptape_nodes.exe_types.param_types.parameter_bool import ParameterBool
from griptape_nodes.exe_types.param_types.parameter_button import ParameterButton
from griptape_nodes.exe_types.param_types.parameter_int import ParameterInt
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.files.file import File
from griptape_nodes.retained_mode.events.budget_events import ATTRIBUTION_HEADER_NAME
from griptape_nodes.retained_mode.events.os_events import ExistingFilePolicy
from griptape_nodes.traits.options import Options
from griptape_nodes.utils.budget_refusal import BudgetExceededError, refusal_from_exception
from griptape_nodes.utils.budget_refusal import describe as describe_budget_refusal
from griptape_nodes.utils.budget_refusal import log_line as budget_log_line

from griptape_nodes_library.proxy.hosted_artifacts import (
    HostedArtifact,
    HostedArtifactError,
    HostedArtifactUnavailableError,
    artifact_download_headers,
    fetch_hosted_artifacts,
)
from griptape_nodes_library.proxy.output_size import format_gb
from griptape_nodes_library.proxy.provider_asset_access import (
    missing_proxy_credential_error,
    resolve_proxy_base,
    resolve_proxy_credential,
)
from griptape_nodes_library.proxy.proxy_api_key_providers import get_proxy_api_key_provider_config
from griptape_nodes_library.proxy.proxy_auth_provider_parameter import ProxyAuthProviderParameter
from griptape_nodes_library.utils.cloud_credential_utils import MissingCredentialError
from griptape_nodes_library.utils.griptape_cloud_headers import build_griptape_cloud_headers_async
from griptape_nodes_library.utils.model_invocation import declare_model_invocation
from griptape_nodes_library.utils.node_error_utils import (
    FieldValue,
    error_fields,
    error_response,
    parse_error_body,
    provider_error_fields,
    provider_error_message,
    request_id_from_headers,
)

if TYPE_CHECKING:
    from griptape_nodes.retained_mode.managers.authorization_checkpoint import CheckpointDenial

logger = logging.getLogger("griptape_nodes")

__all__ = ["GriptapeProxyNode", "extract_proxy_error_message", "require_proxy_credential"]

STATUS_QUEUED = "QUEUED"
STATUS_CANCELLED = "CANCELLED"
STATUS_RUNNING = "RUNNING"
STATUS_ERRORED = "ERRORED"
STATUS_FAILED = "FAILED"
STATUS_COMPLETED = "COMPLETED"
STATUS_TIMED_OUT = "TIMED_OUT"

# Number of HTTP client errors (4xx) that indicate a permanent failure not worth retrying.
HTTP_CLIENT_ERROR_MIN = 400
HTTP_CLIENT_ERROR_MAX = 500
# A 3xx that survives redirect-following is as permanent as a 4xx, so neither is retried.
HTTP_REDIRECT_MIN = 300
# Short delay before the single retry on a transient download failure.
DOWNLOAD_RETRY_DELAY_SECONDS = 1.0
# How long a run keeps starting new attempts to retrieve a completed generation's media. Griptape Cloud can
# host media some time after the generation completes, so this is minutes rather than seconds.
HOSTED_MEDIA_WAIT_SECONDS = 120
HOSTED_MEDIA_RETRY_INITIAL_DELAY_SECONDS = 5
HOSTED_MEDIA_RETRY_MAX_DELAY_SECONDS = 20
# True while a run parses its result. Refresh runs on its own thread, where this is False: it
# blocks its caller, so it checks once. A node attribute would leak from a run into a Refresh
# clicked during that run.
_waits_for_hosted_media: ContextVar[bool] = ContextVar("waits_for_hosted_media", default=False)
# The proxy accepts cancellation only while a generation is still QUEUED; it answers
# 400 once the work has been dispatched to the provider.
HTTP_BAD_REQUEST = 400

# Header that asks the proxy not to host a generation's outputs; the node downloads them
# straight from the provider instead. The proxy answers 400 on models that do not support it.
DIRECT_DOWNLOAD_HEADER = "X-GTC-Proxy-Direct-Download"
DIRECT_DOWNLOAD_PARAMETER = "direct_download"
# Outputs estimated above this must use direct download rather than be re-hosted by Griptape
# Cloud. This is 4 GiB (about 4.29 GB), matching the server's PROXY_ARTIFACT_MAX_BYTES hosting
# cap; an artifact over it is never hosted. Messages show it via format_gb (decimal GB).
DIRECT_DOWNLOAD_REQUIRED_BYTES = 4 * 1024**3
DOWNLOAD_STREAM_CHUNK_BYTES = 1024 * 1024
# Cancellation is cleanup on the way out of a cancelled node, so it gets a short timeout.
CANCEL_REQUEST_TIMEOUT_SECONDS = 10


class CancelOutcome(StrEnum):
    """What a best-effort server-side cancel request actually achieved."""

    # The proxy dropped the generation while it was still queued; no billable work ran.
    CANCELLED = "cancelled"
    # The generation had already been dispatched, so it runs to completion and is billed.
    ALREADY_STARTED = "already_started"
    # The cancel request never got an answer; the generation's fate is unknown.
    UNKNOWN = "unknown"


class GenerationFailedError(NodeError):
    """The provider accepted a generation and then ended it as FAILED or ERRORED."""


class GenerationSubmitError(NodeError):
    """The proxy refused a generation request or could not be reached."""


class GenerationIncompleteError(NodeError):
    """The generation was submitted but its result never arrived: polling gave up or timed out,
    or the result could not be fetched."""


def extract_proxy_error_message(response_json: dict[str, Any]) -> str:
    """The provider's reason from a failed proxy response, or "" if it has none.

    Tries status_detail.details (user-oriented), then a top-level error, then a top-level
    detail or message.
    """
    if not response_json:
        return ""

    # First, try to extract from status_detail.details (user-oriented message)
    status_detail = response_json.get("status_detail")
    if status_detail and isinstance(status_detail, dict):
        details = status_detail.get("details")
        if details:
            return str(details)

    # Try top-level error field
    error = response_json.get("error")
    if error:
        if isinstance(error, dict):
            return str(error.get("message") or error.get("error") or error)
        return str(error)

    # A top-level "detail" or "message", as FastAPI-style APIs send
    return provider_error_message(response_json) or ""


def require_proxy_credential(api_key_name: str, *, attempted: str) -> str:
    """Return the credential used for proxy requests.

    Resolution spans GT_CLOUD_PROXY_API_KEY, the Griptape Nodes License, and `api_key_name`
    (see `resolve_proxy_credential`), so the failure message names every credential the proxy
    accepts rather than only the last one checked.

    Args:
        api_key_name: The API key secret checked after the debug override and the License.
        attempted: What the credential was needed for, worded into the failure message.

    Raises:
        MissingCredentialError: If no source holds a usable credential. It is a ValueError.
    """
    credential = resolve_proxy_credential(api_key_name)
    if not credential.value:
        raise missing_proxy_credential_error(credential, attempted=attempted)
    return credential.value


class GriptapeProxyNode(SuccessFailureNode, ABC):
    """Base class for nodes that use the Griptape Cloud v2 async model proxy API.

    This class provides common functionality for nodes that:
    1. Submit generation requests to POST /api/proxy/v2/models/{model_id}
    2. Poll generation status via GET /api/proxy/v2/generations/{generation_id}
    3. Handle terminal states (COMPLETED, FAILED, ERRORED, CANCELLED)
    4. Fetch final results from GET /api/proxy/v2/generations/{generation_id}/result
    5. Cancel a still-queued generation via POST /api/proxy/v2/generations/{generation_id}/cancel
       when the node's execution is cancelled

    Subclasses must implement:
    - _build_payload(): Build the request payload for generation submission
    - _parse_result(): Parse the model-specific result data
    - _set_safe_defaults(): Clear output parameters on error

    This base class handles all polling logic, API error handling, and status management.
    """

    SERVICE_NAME = "Griptape"
    API_KEY_NAME = "GT_CLOUD_API_KEY"

    # Polling configuration
    DEFAULT_POLL_INTERVAL = 5
    DEFAULT_MAX_ATTEMPTS = 120  # 10 minutes with 5s intervals

    # Seconds to wait for the create call. The proxy validates and bills a URL input while handling it,
    # so a node whose inputs the proxy downloads first (large URL inputs) sets this higher.
    SUBMIT_TIMEOUT_SECONDS: float = 60

    # Subclasses that download media set this to the destination for saved output.
    _output_file: ProjectFileParameter

    # Subclasses whose model accepts the direct-download header set this to True. The node then
    # shows a `direct_download` option and must implement `_direct_download_result_urls`.
    SUPPORTS_DIRECT_DOWNLOAD = False

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        # Compute API base once; GT_CLOUD_PROXY_BASE_URL overrides just the proxy
        # without affecting other engine systems that use GT_CLOUD_BASE_URL.
        self._proxy_base = resolve_proxy_base()
        # Hosted artifact lists, keyed by generation id. Cleared when a run or a Refresh
        # starts so a stale list is not reused across them, while a node reading several
        # artifacts of one generation still lists them once.
        self._hosted_artifact_lists: dict[str, list[HostedArtifact]] = {}
        # Completed-result JSON per generation id, kept in direct-download mode so the media
        # load reuses the `/result` fetch that `_process_generation` already made.
        self._direct_download_results: dict[str, dict[str, Any]] = {}
        self._user_auth_info: str | None = None
        self._api_key_provider: ProxyAuthProviderParameter | None = None
        self._initialize_api_key_provider()

        # Assigned by subclasses whose model selection is a license-filtered dropdown:
        # they construct a `ModelAccessComponent` over their model parameter and store it
        # here, which is what wires the dropdown into `after_value_set`,
        # `_get_api_model_id`, `_get_catalog_model_id`, and the `_begin_generation` gate.
        # Stays None on the subclasses bound to a single model.
        self._model_access: ModelAccessComponent | None = None

        default_timeout = self.DEFAULT_MAX_ATTEMPTS * self.DEFAULT_POLL_INTERVAL
        self.add_parameter(
            ParameterInt(
                name="timeout",
                default_value=default_timeout,
                tooltip="Polling timeout in seconds. Set to 0 for no timeout.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                min_val=0,
                max_val=86400,
            )
        )

        if self.SUPPORTS_DIRECT_DOWNLOAD:
            with ParameterGroup(name="direct_download_settings", ui_options={"collapsed": True}) as direct_group:
                ParameterBool(
                    name=DIRECT_DOWNLOAD_PARAMETER,
                    default_value=False,
                    tooltip=(
                        "Download outputs straight from the provider to this machine, skipping Griptape Cloud "
                        "hosting. Use it for very large outputs. Griptape Cloud does not keep the outputs, so "
                        "Refresh fetches them from the provider again and fails once the provider has removed them."
                    ),
                    allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                )
            self.add_node_element(direct_group)

    def _direct_download_enabled(self) -> bool:
        """Whether this run asks the proxy not to host outputs and downloads them directly."""
        if not self.SUPPORTS_DIRECT_DOWNLOAD:
            return False
        return bool(self.get_parameter_value(DIRECT_DOWNLOAD_PARAMETER))

    def _has_result_url_mapping(self) -> bool:
        """Whether the subclass implements ``_direct_download_result_urls``."""
        return type(self)._direct_download_result_urls is not GriptapeProxyNode._direct_download_result_urls

    def _direct_download_result_urls(self, result_json: dict[str, Any]) -> list[tuple[str, str]]:  # noqa: ARG002
        """Map a completed provider result to ``(ArtifactKind, url)`` pairs, in hosted-index order.

        Subclasses with ``SUPPORTS_DIRECT_DOWNLOAD = True`` must override this. The URLs are
        the provider's own output URLs and are downloaded without any Griptape credential. Nodes that
        implement it also fall back to these URLs in hosted mode when the proxy failed to host
        an artifact of a generation that completed.
        """
        msg = f"{type(self).__name__} supports direct download but does not implement _direct_download_result_urls."
        raise NotImplementedError(msg)

    def _estimate_output_bytes(self) -> int | None:
        """Estimate the size of the output in decimal bytes before submitting, or None if unknown.

        Subclasses override this using their input probe. See ``proxy.output_size`` for helpers.
        """
        return None

    def _initialize_api_key_provider(self) -> None:
        provider_config = get_proxy_api_key_provider_config(type(self).__name__)
        if not provider_config:
            return

        self._api_key_provider = ProxyAuthProviderParameter(node=self, provider_config=provider_config)
        self._api_key_provider.add_parameters()

    def _create_status_parameters(
        self,
        *,
        result_details_tooltip: str = "Details about the operation result",
        result_details_placeholder: str = "Details on the operation will be presented here.",
        parameter_group_initially_collapsed: bool = True,
    ) -> None:
        super()._create_status_parameters(
            result_details_tooltip=result_details_tooltip,
            result_details_placeholder=result_details_placeholder,
            parameter_group_initially_collapsed=parameter_group_initially_collapsed,
        )
        # Inject generation_id, generation_status, and a Refresh button into the Status group.
        # The button is the affordance that lets users recover a result after timeout
        # without re-running the workflow.
        status_group = self.status_component.get_parameter_group()
        status_group.add_child(
            ParameterString(
                name="generation_id",
                default_value="",
                tooltip="Griptape Cloud generation ID. Preserved across timeouts and failures so the result can be recovered via the Refresh button.",
                allowed_modes={ParameterMode.OUTPUT},
                settable=False,
                hide=True,
                hide_property=True,
            )
        )
        status_group.add_child(
            ParameterString(
                name="generation_status",
                default_value="",
                tooltip="Latest known status of the generation (e.g., RUNNING, COMPLETED, TIMED_OUT).",
                placeholder_text="QUEUED · RUNNING · COMPLETED · FAILED",
                allowed_modes={ParameterMode.OUTPUT},
                settable=False,
            )
        )
        status_group.add_child(
            ParameterButton(
                name="generation_refresh",
                label="Refresh / Retrieve Result",
                icon="refresh-cw",
                variant="secondary",
                full_width=True,
                tooltip="Re-check the generation status and pull the result onto the node if completed.",
                on_click=self._on_refresh_clicked,
            )
        )

    def register_user_auth_info(self, user_auth_info: str | None) -> None:
        """Register optional user auth info to send with generation submissions."""
        self._user_auth_info = user_auth_info

    def before_value_set(self, parameter: Parameter, value: Any) -> Any:
        # Options converters run before ParameterInt's int coercion, so a numeric string such as
        # "8" from an API client would otherwise be replaced by the first choice.
        if isinstance(value, str):
            for options in parameter.find_elements_by_type(Options):
                for choice in options.choices:
                    if not isinstance(choice, str) and str(choice) == value.strip():
                        return choice
        return super().before_value_set(parameter, value)

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        super().after_value_set(parameter, value)
        if self._api_key_provider:
            self._api_key_provider.after_value_set(parameter, value)
        if self._model_access is not None:
            self._model_access.on_value_set(parameter, value)

    def validate_before_node_run(self) -> list[Exception] | None:
        """Refuse a model the caller's license denies, alongside the node's input checks.

        Subclasses append their own input validation to the list this returns, so
        reporting the denial here stops a missing prompt or image from being the only
        thing an artist hears about when the real blocker is the license. `super()`
        also resets the status parameters, so it must run either way.
        `_begin_generation` re-checks the selection for execution paths that skip
        validation entirely.
        """
        exceptions = super().validate_before_node_run() or []
        if self._model_access is None:
            return exceptions or None
        denial = self._model_access.selection_denial()
        if denial is None:
            return exceptions or None
        exceptions.append(RuntimeError(denial.reason()))
        return exceptions

    def _get_selected_model_id(self) -> str:
        """The provider model id the model dropdown currently stores.

        The dropdown stores the provider's own id for the model, which is what a
        node building a request URL or payload needs. Reading it through here
        rather than by name keeps the parameter's name in one place: it is
        `model` on most nodes but `model_name` or `model_id` on others.

        Returns:
            str: The stored provider model id, or `""` when there is no
                model-access component installed or nothing is selected.
        """
        if self._model_access is None:
            return ""
        return self._model_access.selected_value or ""

    def _prepare_user_auth_info(self) -> None:
        self.register_user_auth_info(None)
        if not self._api_key_provider or not self._api_key_provider.is_user_auth_enabled():
            return

        user_auth_info = self._api_key_provider.get_user_auth_info()
        self.register_user_auth_info(user_auth_info)

    @abstractmethod
    async def _build_payload(self) -> dict[str, Any]:
        """Build the request payload for generation submission.

        This method must be implemented by subclasses to build the model-specific
        payload that will be sent to POST /api/proxy/v2/models/{model_id}.

        This method is async to support operations like image downloading/encoding.

        Returns:
            dict: The request payload to send to the API
        """

    @abstractmethod
    async def _parse_result(self, result_json: dict[str, Any], generation_id: str) -> None:
        """Parse the model-specific result data and set output parameters.

        This method must be implemented by subclasses to read whatever the
        provider reported alongside its media (ids, text, seeds, timings) from
        GET /api/proxy/v2/generations/{generation_id}/result and set the
        appropriate output parameters.

        Generated media does not come from here: the proxy hosts it and lists it
        in one shape for every model, so a subclass reaches it with
        ``_save_generated_media`` or ``_load_generated_media`` rather than
        locating a provider URL or a base64 blob in ``result_json``.

        Args:
            result_json: The JSON response from the /result endpoint
            generation_id: The generation ID for this request
        """

    @abstractmethod
    def _set_safe_defaults(self) -> None:
        """Clear all output parameters on error.

        This method must be implemented by subclasses to reset all output
        parameters to safe default values when an error occurs.
        """

    def _extract_error_message(self, response_json: dict[str, Any]) -> str:
        """Extract error message from failed/errored generation response.

        Default implementation follows this hierarchy:
        1. status_detail.details (user-oriented message)
        2. top-level error field
        3. top-level detail or message field

        Return only the provider's reason, or "" if the response has none. The caller words the
        message around it and attaches the full response, so don't add the node's name or paste
        the response in.

        Subclasses can override this to add model-specific error extraction logic.

        Args:
            response_json: The JSON response from the generation status endpoint
                          when status is FAILED or ERRORED

        Returns:
            str: The provider's reason, or "" if there is none
        """
        return extract_proxy_error_message(response_json)

    def _get_api_model_id(self) -> str:
        """Get the API model ID for this generation.

        Subclasses can override this if they need to map the dropdown value to a
        differently-shaped API ID (e.g. an operation suffix in the URL path). By
        default, returns the dropdown's stored provider model id; falls back to
        the raw 'model' parameter value when no model-access component is
        installed.

        Returns:
            str: The model ID to use in the API request
        """
        if self._model_access is not None:
            return self._get_selected_model_id()
        return self.get_parameter_value("model") or ""

    def _get_catalog_model_id(self) -> str:
        """Get the model ID used to resolve this node's declared catalog model.

        The declaration layer resolves this through the catalog's
        `provider_model_id`, so the bare stored value is what it needs. Falls
        back to `_get_api_model_id()` when no model-access component is installed.

        Subclasses whose `_get_api_model_id()` decorates the id with an operation
        suffix for the URL path (e.g. `grok-imagine-video:generate`) do not need
        to override this: the stored value is already the bare provider id.

        Returns:
            str: The model ID to match against declared catalog models
        """
        if self._model_access is not None:
            return self._get_selected_model_id()
        return self._get_api_model_id()

    def _validate_api_key(self) -> str:
        """Validate and return the credential used for proxy requests, per `require_proxy_credential`.

        Clears the outputs before raising, so a missing credential leaves no stale result.

        Returns:
            str: The credential to send as the bearer token

        Raises:
            MissingCredentialError: If no source holds a usable credential. It is a ValueError.
        """
        try:
            return require_proxy_credential(self.API_KEY_NAME, attempted=f"run {self.name}")
        except MissingCredentialError:
            self._set_safe_defaults()
            raise

    def _log(self, message: str) -> None:
        """Log a message with error suppression."""
        with suppress(Exception):
            logger.info(message)

    def _log_auth_header_summary(self, context: str, headers: dict[str, str]) -> None:
        authorization = headers.get("Authorization", "")
        auth_scheme, _, auth_value = authorization.partition(" ")
        proxy_auth_info = headers.get("X-GTC-PROXY-AUTH-INFO", "")
        attribution = headers.get(ATTRIBUTION_HEADER_NAME, "")
        self._log(
            f"{context} auth headers: "
            f"authorization_present={bool(authorization)}, "
            f"authorization_scheme={auth_scheme or 'missing'}, "
            f"authorization_value_length={len(auth_value)}, "
            f"proxy_auth_info_present={bool(proxy_auth_info)}, "
            f"proxy_auth_info_length={len(proxy_auth_info)}, "
            f"attribution_present={bool(attribution)}, "
            f"attribution_value_length={len(attribution)}"
        )

    def _elide_base64_in_payload(self, payload: dict[str, Any]) -> str:
        """Create a log-safe version of payload with base64 data elided.

        Replaces base64 strings in data URIs with length indicators to make logs readable.
        Example: "data:image/png;base64,iVBORw0K..." becomes "data:image/png;base64,[123 chars]"

        Args:
            payload: The payload dictionary to process

        Returns:
            JSON string with base64 data elided
        """

        def elide_value(obj: Any, *, key: str | None = None) -> Any:
            if isinstance(obj, str):
                # Match data URIs with base64 encoding
                match = re.match(r"^(data:[^;]+;base64,)(.+)$", obj)
                if match:
                    prefix, b64_data = match.groups()
                    return f"{prefix}[{len(b64_data)} chars]"
                if key == "bytesBase64Encoded":
                    return f"[{len(obj)} chars base64]"
                # Truncate any long string (>100 chars) to first 100 chars
                if len(obj) > 100:
                    return f"{obj[:100]}... [{len(obj)} chars total]"
                return obj
            elif isinstance(obj, dict):
                return {k: elide_value(v, key=k) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [elide_value(item) for item in obj]
            return obj

        elided = elide_value(payload)
        return json.dumps(elided, indent=2)

    async def _submit_generation(
        self, payload: dict[str, Any], headers: dict[str, str], api_model_id: str
    ) -> str | None:
        """Submit generation request to the v2 API.

        Args:
            payload: The request payload
            headers: HTTP headers including Authorization
            api_model_id: The model ID to use in the URL

        Returns:
            str | None: The generation ID if successful, None otherwise

        Raises:
            GenerationSubmitError: If the API request fails
        """
        proxy_url = urljoin(self._proxy_base, f"models/{api_model_id}")
        self._log(f"Submitting generation request to {proxy_url}")
        self._log(f"Request payload:\n{self._elide_base64_in_payload(payload)}")

        try:
            async with httpx.AsyncClient() as client:
                request_headers = headers.copy()
                if self._user_auth_info:
                    request_headers["X-GTC-PROXY-AUTH-INFO"] = self._user_auth_info
                if self._direct_download_enabled():
                    request_headers[DIRECT_DOWNLOAD_HEADER] = "true"
                self._log_auth_header_summary("Submitting generation request", request_headers)
                response = await client.post(
                    proxy_url, json=payload, headers=request_headers, timeout=self.SUBMIT_TIMEOUT_SECONDS
                )
                response.raise_for_status()
                response_json = response.json()
                self._log("Request submitted successfully")
        except httpx.HTTPStatusError as e:
            self._log(f"HTTP error: {e.response.status_code} - {e.response.text}")
            halt = self._budget_halt_for(e)
            if halt is not None:
                self._set_safe_defaults()
                self._set_status_results(was_successful=False, result_details=str(halt))
                raise halt from e
            raise self._http_error(e.response) from e
        except Exception as e:
            self._log(f"Request failed: {e}")
            msg = f"Could not reach Griptape Cloud to start the generation: {e}"
            raise GenerationSubmitError(msg) from e

        generation_id = response_json.get("generation_id")
        if generation_id:
            self._log(f"Submitted. generation_id={generation_id}")
            return str(generation_id)

        self._log("No generation_id returned from POST response")
        return None

    def _budget_halt_for(self, exc: Exception) -> BudgetExceededError | None:
        """Return the halt to raise when Griptape Cloud refused this call over budget, or None.

        Scoped to the proxy's own host. The log line carries the figures and spend_id the
        message leaves out.
        """
        refusal = refusal_from_exception(exc, cloud_host=urlsplit(self._proxy_base).hostname or "")
        if refusal is None:
            return None

        logger.error("%s: %s", self.name, budget_log_line(refusal))
        return BudgetExceededError(describe_budget_refusal(refusal, node_name=self.name), refusal, node_name=self.name)

    @staticmethod
    def _provider_failure_message(reason: str, fallback: str) -> str:
        """The message for a failure the provider explained, or `fallback` if it gave no reason.

        A reason that is really the provider's error body, such as a JSON string in
        `status_detail.details`, is reduced to the message inside it.
        """
        reason = reason.strip()
        body = parse_error_body(reason) if reason else None
        if body is not None:
            reason = provider_error_message(body) or ""
        if not reason:
            return fallback
        if reason[-1] not in ".!?":
            reason += "."
        return f"The provider could not process the request: {reason}"

    @staticmethod
    def _provider_reason_fields(reason: str) -> dict[str, FieldValue]:
        """The provider's error code, rejected parameter, and request ID from a reason that is an error body."""
        body = parse_error_body(reason) if reason else None
        return provider_error_fields(body)

    def _http_error(self, response: httpx.Response) -> GenerationSubmitError:
        """Build the error for a request the proxy answered with an HTTP error.

        Args:
            response: The HTTP response object

        Returns:
            GenerationSubmitError: The reason as the message, with the status code and body attached
        """
        fields = error_fields(status_code=response.status_code, request_id=request_id_from_headers(response.headers))
        try:
            error_json = response.json()
        except Exception:
            text = response.text.strip()
            msg = f"Griptape Cloud refused the request: {text}" if text else "Griptape Cloud refused the request."
            return GenerationSubmitError(msg, fields=fields)
        if not isinstance(error_json, dict):
            return GenerationSubmitError(f"Griptape Cloud refused the request: {error_json}", fields=fields)
        reason = self._extract_error_message(error_json) or provider_error_message(error_json) or ""
        msg = self._provider_failure_message(reason, "Griptape Cloud refused the request.")
        fields = {**provider_error_fields(error_json), **self._provider_reason_fields(reason), **fields}
        return GenerationSubmitError(msg, fields=fields, response=error_response(error_json))

    @staticmethod
    def _json_or_none(response: httpx.Response) -> Any:
        """The response body as JSON, or None if it is not JSON."""
        try:
            return response.json()
        except Exception:
            return None

    def _handle_terminal_status(self, status: str, result_json: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
        """Handle terminal generation statuses.

        Returns:
            tuple: (is_terminal, result_json_or_none)

        Raises:
            GenerationFailedError: If the provider ended the generation as FAILED or ERRORED.
        """
        if status == STATUS_COMPLETED:
            return True, result_json

        generation_id = self.parameter_output_values.get("generation_id", "") or ""

        if status in [STATUS_FAILED, STATUS_ERRORED]:
            logger.error("%s: Generation failed with status: %s", self.name, status)
            logger.error("%s: Error response: %s", self.name, result_json)
            self._set_safe_defaults()
            self.parameter_output_values["generation_id"] = generation_id
            self.parameter_output_values["generation_status"] = status
            reason = self._extract_error_message(result_json) or provider_error_message(result_json) or ""
            error_message = self._provider_failure_message(
                reason, f"The generation ended as {status} and the provider gave no reason."
            )
            self._set_status_results(was_successful=False, result_details=error_message)
            raise GenerationFailedError(
                error_message,
                fields={
                    **error_fields(generation_id=generation_id, status=status),
                    **self._provider_reason_fields(reason),
                },
                response=error_response(result_json),
            )

        if status == STATUS_CANCELLED:
            logger.info("%s: Generation cancelled.", self.name)
            self._set_safe_defaults()
            self.parameter_output_values["generation_id"] = generation_id
            self.parameter_output_values["generation_status"] = status
            status_detail = result_json.get("status_detail", {})
            details = ""
            if isinstance(status_detail, dict):
                details = status_detail.get("details") or ""
            cancel_message = (
                "The generation was cancelled." if not details else f"The generation was cancelled: {details}"
            )
            self._set_status_results(was_successful=False, result_details=cancel_message)
            return True, None

        return False, None

    def _resolve_timeout_seconds(self) -> int:
        try:
            value = self.get_parameter_value("timeout")
        except Exception:
            value = None
        if value is None:
            return self.DEFAULT_MAX_ATTEMPTS * self.DEFAULT_POLL_INTERVAL
        return max(0, int(value))

    async def _request_generation_cancel(self, generation_id: str, headers: dict[str, str]) -> CancelOutcome:
        """POST the proxy's cancel endpoint for a generation.

        Never raises. Cancellation is cleanup, and a failure here must not replace
        the reason the node is unwinding, so every failure mode collapses into a
        ``CancelOutcome`` the caller can report.

        Args:
            generation_id: The generation to cancel
            headers: HTTP headers including Authorization

        Returns:
            CancelOutcome: What the request achieved
        """
        cancel_url = urljoin(self._proxy_base, f"generations/{generation_id}/cancel")
        self._log(f"Requesting cancellation of generation {generation_id}")

        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(cancel_url, headers=headers, timeout=CANCEL_REQUEST_TIMEOUT_SECONDS)
        except Exception as e:
            self._log(f"Cancel request for generation {generation_id} failed: {e}")
            return CancelOutcome.UNKNOWN

        # Both the accepted and the rejected response report the generation's status, and
        # the proxy is authoritative about it — record it so `generation_status` reflects
        # where the work actually ended up rather than the last status polling happened to see.
        with suppress(Exception):
            reported_status = response.json().get("status")
            if reported_status:
                self.parameter_output_values["generation_status"] = reported_status

        # A generation that has already left the queue cannot be cancelled. That is the
        # expected answer whenever the work was picked up quickly, so it is reported as
        # an outcome rather than surfaced as a node error.
        if response.status_code == HTTP_BAD_REQUEST:
            return CancelOutcome.ALREADY_STARTED
        if response.is_success:
            return CancelOutcome.CANCELLED

        self._log(f"Cancel request for generation {generation_id} returned HTTP {response.status_code}")
        return CancelOutcome.UNKNOWN

    async def _cancel_generation_best_effort(self, generation_id: str, headers: dict[str, str]) -> CancelOutcome:
        """Ask the proxy to drop a generation, then record what that achieved.

        The request is shielded because the usual caller is a cancellation unwind: a
        second ``task.cancel()`` landing on this node while the POST is in flight
        would otherwise abandon the request before it reaches the server.

        Args:
            generation_id: The generation to cancel
            headers: HTTP headers including Authorization

        Returns:
            CancelOutcome: What the request achieved
        """
        outcome = await asyncio.shield(self._request_generation_cancel(generation_id, headers))
        self._report_cancellation(generation_id, outcome)
        return outcome

    def _report_cancellation(self, generation_id: str, outcome: CancelOutcome) -> None:
        """Record on the node what the cancel attempt achieved.

        A cancel that could not stop billable work is the case worth telling the user
        about, so each outcome gets its own message. The generation_id is preserved so
        a generation that outlived the cancel can still be recovered via Refresh.

        Args:
            generation_id: The generation the cancel was requested for
            outcome: What the cancel request achieved

        Raises:
            ValueError: If the outcome is not a known CancelOutcome
        """
        match outcome:
            case CancelOutcome.CANCELLED:
                details = (
                    f"Generation `{generation_id}` was cancelled on Griptape Cloud before it started running, "
                    f"so it will not be billed."
                )
            case CancelOutcome.ALREADY_STARTED:
                details = (
                    f"Generation `{generation_id}` had already started and could not be cancelled. It will run to "
                    f"completion and be billed — click the refresh icon on `generation_status` to retrieve its result."
                )
            case CancelOutcome.UNKNOWN:
                details = (
                    f"Cancellation of generation `{generation_id}` could not be confirmed. It may still be running "
                    f"and be billed — click the refresh icon on `generation_status` to check."
                )
            case _:
                msg = f"Unknown cancel outcome: {outcome!r}"
                raise ValueError(msg)

        logger.info("%s: %s", self.name, details)
        self._set_safe_defaults()
        self.parameter_output_values["generation_id"] = generation_id
        self._set_status_results(was_successful=False, result_details=details)

    async def _poll_generation_status(self, generation_id: str, headers: dict[str, str]) -> dict[str, Any] | None:
        """Poll generation status until terminal state is reached.

        Polling costs nothing, so these requests carry no attribution header: the header
        names what a call bills against, and there is no spend here to name. The submit that
        preceded this already attributed the whole generation. The same dict travels on to
        `_cancel_generation_best_effort`, which is likewise free.

        Args:
            generation_id: The generation ID to poll
            headers: HTTP headers including Authorization, built with `attribution=False`

        Returns:
            dict | None: The final status response, or None if the generation was cancelled

        Raises:
            GenerationFailedError: If the provider ended the generation as FAILED or ERRORED.
            GenerationIncompleteError: If polling gave up or timed out.
        """
        get_url = urljoin(self._proxy_base, f"generations/{generation_id}")
        poll_interval = self.DEFAULT_POLL_INTERVAL
        timeout_s = self._resolve_timeout_seconds()
        # None means unbounded (timeout=0 set by user)
        max_attempts = max(1, (timeout_s + poll_interval - 1) // poll_interval) if timeout_s > 0 else None

        attempt = 0
        try:
            async with httpx.AsyncClient() as client:
                while True:
                    # Cooperative cancellation: covers a cancel that lands between awaits,
                    # and callers that set the flag without cancelling the asyncio task.
                    if self.is_cancellation_requested:
                        self._log(f"Cancellation requested while polling generation {generation_id}")
                        await self._cancel_generation_best_effort(generation_id, headers)
                        return None

                    try:
                        self._log(f"Polling attempt #{attempt + 1} for generation {generation_id}")

                        response = await client.get(get_url, headers=headers, timeout=60)
                        response.raise_for_status()
                        result_json = response.json()

                        status = result_json.get("status", "unknown")
                        self._log(f"Status: {status}")
                        self.parameter_output_values["generation_status"] = status

                        is_terminal, terminal_result = self._handle_terminal_status(status, result_json)
                        if is_terminal:
                            return terminal_result

                        attempt += 1

                        # Timeout reached (only when max_attempts is set)
                        if max_attempts is not None and attempt >= max_attempts:
                            break

                        # Still processing (QUEUED or RUNNING), wait before next poll
                        await asyncio.sleep(poll_interval)

                    except (GenerationFailedError, GenerationIncompleteError):
                        # The provider's answer is final; retrying the poll will not change it.
                        raise
                    except httpx.HTTPStatusError as e:
                        self._log(f"HTTP error while polling: {e.response.status_code} - {e.response.text}")
                        # A refusal is final, so stop polling instead of retrying until the timeout.
                        halt = self._budget_halt_for(e)
                        if halt is not None:
                            self._set_safe_defaults()
                            self.parameter_output_values["generation_id"] = generation_id
                            self._set_status_results(was_successful=False, result_details=str(halt))
                            raise halt from e
                        attempt += 1
                        if max_attempts is not None and attempt >= max_attempts:
                            self._set_safe_defaults()
                            self.parameter_output_values["generation_id"] = generation_id
                            error_msg = "Lost contact with Griptape Cloud while waiting for the generation."
                            self._set_status_results(was_successful=False, result_details=error_msg)
                            raise GenerationIncompleteError(
                                error_msg,
                                fields=error_fields(generation_id=generation_id, status_code=e.response.status_code),
                                response=error_response(self._json_or_none(e.response)),
                            ) from e
                        await asyncio.sleep(poll_interval)
                    except Exception as e:
                        self._log(f"Error while polling: {e}")
                        attempt += 1
                        if max_attempts is not None and attempt >= max_attempts:
                            self._set_safe_defaults()
                            self.parameter_output_values["generation_id"] = generation_id
                            error_msg = f"Lost contact with Griptape Cloud while waiting for the generation: {e}"
                            self._set_status_results(was_successful=False, result_details=error_msg)
                            raise GenerationIncompleteError(
                                error_msg, fields=error_fields(generation_id=generation_id)
                            ) from e
                        await asyncio.sleep(poll_interval)
        except asyncio.CancelledError:
            # The engine cancels this node's task, which with a 5s poll interval almost
            # always lands mid-sleep — so this, not the flag check above, is the load-bearing
            # path. Ask the proxy to drop the generation before unwinding so queued work is
            # not billed for a result nobody will see, then let the cancellation stand.
            with suppress(asyncio.CancelledError):
                await self._cancel_generation_best_effort(generation_id, headers)
            raise

        # Timeout reached — preserve generation_id so the user can recover via Refresh
        self._log("Polling timed out waiting for result")
        self._set_safe_defaults()
        self.parameter_output_values["generation_id"] = generation_id
        self.parameter_output_values["generation_status"] = STATUS_TIMED_OUT
        error_msg = (
            f"The generation did not finish within {timeout_s} second{'' if timeout_s == 1 else 's'}. "
            "It may still be running on Griptape Cloud. Click the refresh icon on 'generation_status' "
            "to check again and pull the result onto this node."
        )
        self._set_status_results(was_successful=False, result_details=error_msg)
        raise GenerationIncompleteError(error_msg, fields=error_fields(generation_id=generation_id))

    async def _fetch_generation_result(self, generation_id: str) -> dict[str, Any] | None:
        """Fetch the final result from the /result endpoint.

        Args:
            generation_id: The generation ID

        Returns:
            dict | None: The result JSON or dict containing raw bytes, or None if there is no credential

        Raises:
            GenerationIncompleteError: If the result could not be fetched.
        """
        result_url = urljoin(self._proxy_base, f"generations/{generation_id}/result")
        self._log(f"Fetching result from {result_url}")

        try:
            api_key = self._validate_api_key()
        except ValueError as e:
            self._handle_api_key_validation_error(e)
            return None

        # Retrieves a generation already paid for, so there is no fresh spend to attribute.
        headers = await build_griptape_cloud_headers_async(api_key, attribution=False)
        self._log_auth_header_summary("Fetching generation result", headers)
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(result_url, headers=headers, timeout=300)
                response.raise_for_status()
        except httpx.HTTPStatusError as e:
            self._log(f"HTTP error fetching result: {e.response.status_code} - {e.response.text}")
            self._set_safe_defaults()
            halt = self._budget_halt_for(e)
            if halt is not None:
                self._set_status_results(was_successful=False, result_details=str(halt))
                raise halt from e
            error_msg = "The generation finished, but Griptape Cloud refused to return its result."
            self._set_status_results(was_successful=False, result_details=error_msg)
            raise GenerationIncompleteError(
                error_msg,
                fields=error_fields(generation_id=generation_id, status_code=e.response.status_code),
                response=error_response(self._json_or_none(e.response)),
            ) from e
        except Exception as e:
            self._log(f"Error fetching result: {e}")
            self._set_safe_defaults()
            error_msg = f"The generation finished, but its result could not be downloaded: {e}"
            self._set_status_results(was_successful=False, result_details=error_msg)
            raise GenerationIncompleteError(error_msg, fields=error_fields(generation_id=generation_id)) from e
        else:
            # Check Content-Type to determine if response is JSON or binary
            content_type = response.headers.get("content-type", "").lower()

            if "application/json" in content_type:
                result_json = response.json()
                self._log("Result fetched successfully (JSON)")
                if self._has_result_url_mapping():
                    self._direct_download_results[generation_id] = result_json
                return result_json

            # Handle binary responses (raw audio, video, etc.)
            self._log(f"Result fetched successfully (binary, content-type: {content_type})")
            return {"raw_bytes": response.content}

    def _handle_api_key_validation_error(self, e: ValueError) -> None:
        """Handle API key validation errors."""
        self._set_safe_defaults()
        self._set_status_results(was_successful=False, result_details=str(e))
        self._handle_failure_exception(e)

    def _handle_payload_build_error(self, e: Exception) -> None:
        """Handle payload building errors."""
        self._set_safe_defaults()
        error_msg = f"Failed to build the request: {e}"
        self._set_status_results(was_successful=False, result_details=error_msg)
        self._handle_failure_exception(e)

    def _handle_output_requires_direct_download(self, estimate_bytes: int) -> None:
        """Handle an output estimated too large to be hosted by Griptape Cloud."""
        self._set_safe_defaults()
        too_large = (
            f"The output is estimated at {format_gb(estimate_bytes)} (1 GB = 1,000,000,000 bytes), "
            f"which is over the {format_gb(DIRECT_DOWNLOAD_REQUIRED_BYTES)} limit for outputs hosted by "
            "Griptape Cloud. "
        )
        if self.SUPPORTS_DIRECT_DOWNLOAD:
            error_msg = (
                too_large + "Turn on 'Direct Download' in the advanced settings and run the node again, "
                "or reduce the resolution, duration or frame count."
            )
            fields = error_fields(parameter=DIRECT_DOWNLOAD_PARAMETER)
        else:
            error_msg = too_large + "Reduce the resolution, duration or frame count and run the node again."
            fields = error_fields()
        self._set_status_results(was_successful=False, result_details=error_msg)
        self._handle_failure_exception(NodeError(error_msg, fields=fields))

    def _handle_missing_model_id(self) -> None:
        """Handle missing model ID error."""
        self._set_safe_defaults()
        error_msg = "No model is selected. Choose a model and run the node again."
        self._set_status_results(was_successful=False, result_details=error_msg)
        self._handle_failure_exception(NodeError(error_msg))

    def _handle_denied_model(self, denial: CheckpointDenial) -> None:
        """Handle a dropdown selection the license policy does not permit."""
        self._set_safe_defaults()
        error_msg = denial.reason()
        self._set_status_results(was_successful=False, result_details=error_msg)
        self._handle_failure_exception(NodeError(error_msg))

    def _handle_submission_error(self, e: GenerationSubmitError) -> None:
        """Handle generation submission errors."""
        self._set_safe_defaults()
        self._set_status_results(was_successful=False, result_details=str(e))
        self._handle_failure_exception(e)

    def _handle_budget_halt(self, e: BudgetExceededError) -> None:
        """Handle a call Griptape Cloud refused over budget.

        Routed like any other failure, so a wired Failed output can fall back to a model the
        budget does not cover. The call that was refused has already set the outputs and status.
        """
        self._handle_failure_exception(e)

    def _handle_generation_failed(self, e: GenerationFailedError) -> None:
        """Handle a generation the provider ended as FAILED or ERRORED.

        The poll that saw the terminal status has already set the outputs and status.
        """
        self._handle_failure_exception(e)

    def _failure_details(self) -> str:
        """The failure a subclass reported with _set_status_results, for the error the base raises."""
        details = self.get_parameter_value("result_details")
        if isinstance(details, str) and details.strip():
            return details.strip()
        return "The generation finished, but its result could not be used."

    def _handle_result_parsing_error(self, e: Exception) -> None:
        """Handle result parsing errors."""
        self._log(f"Error parsing result: {e}")
        self._set_safe_defaults()
        error_msg = f"Failed to parse generation result: {e}"
        self._set_status_results(was_successful=False, result_details=error_msg)
        self._handle_failure_exception(e)

    async def _begin_generation(self, headers: dict[str, str]) -> str | None:
        """Gate the model, declare the invocation, and submit; return the generation id.

        Args:
            headers: Headers for the billable POST -- attributed; this is the call that spends.

        Returns:
            str | None: The generation id to poll, or None if the run was stopped before it.
        """
        # Re-check the dropdown selection against the license policy: it may have
        # been permitted when the node was built and denied since. Both gates run
        # ahead of `_build_payload`, which uploads input images and videos to public
        # storage on the nodes that hand the provider a URL rather than bytes; a
        # denied model must not cost the caller that upload. The dropdown check runs
        # before the invocation declaration so the failure carries the dropdown's
        # own reason.
        if self._model_access is not None:
            selection_denial = self._model_access.selection_denial()
            if selection_denial is not None:
                self._handle_denied_model(selection_denial)
                return None

        # Declare the invocation so the engine's permission layer can gate it
        # before any network call. The proxy still enforces server-side; this is
        # the engine-side gate, so a denied invocation fails fast here. The
        # declaration resolves the bare provider model id, which may differ from
        # the URL-path id (e.g. when the latter carries an operation suffix).
        declaration = await declare_model_invocation(self, self._get_catalog_model_id())
        if declaration.failed():
            self._set_safe_defaults()
            details = str(declaration.result_details or "This model is not permitted for your account.")
            self._set_status_results(was_successful=False, result_details=details)
            self._handle_failure_exception(NodeError(details))
            return None

        # Block an output too large to host before `_build_payload`, so nothing is uploaded.
        # A broken estimator must not block runs, so a failure to estimate is logged and skipped.
        try:
            # Off the event loop: estimators probe the input (e.g. ffprobe) synchronously.
            estimate_bytes = await asyncio.to_thread(self._estimate_output_bytes)
        except Exception as e:
            self._log(f"Could not estimate the output size, skipping the size check: {e}")
            estimate_bytes = None
        if (
            estimate_bytes is not None
            and estimate_bytes > DIRECT_DOWNLOAD_REQUIRED_BYTES
            and not self._direct_download_enabled()
        ):
            self._handle_output_requires_direct_download(estimate_bytes)
            return None

        # Build payload
        try:
            payload = await self._build_payload()
        except Exception as e:
            self._handle_payload_build_error(e)
            return None

        # Get API model ID
        api_model_id = self._get_api_model_id()
        if not api_model_id:
            self._handle_missing_model_id()
            return None

        # Submit request to get generation ID
        try:
            generation_id = await self._submit_generation(payload, headers, api_model_id)
            if not generation_id:
                self._set_safe_defaults()
                error_msg = "Griptape Cloud accepted the request but did not return a generation ID."
                self._set_status_results(was_successful=False, result_details=error_msg)
                self._handle_failure_exception(GenerationSubmitError(error_msg))
                return None
        except GenerationSubmitError as e:
            self._handle_submission_error(e)
            return None

        # Store generation_id so the Refresh affordance can recover the result on timeout/failure.
        # Subclasses declare a `generation_id` output parameter; writing here surfaces the value to the UI.
        self.parameter_output_values["generation_id"] = generation_id

        return generation_id

    async def _process_generation(self) -> None:
        """Main processing logic that orchestrates the generation flow.

        This method handles:
        1. API key validation
        2. Payload building
        3. Generation submission
        4. Status polling
        5. Result fetching and parsing
        """
        # Clear execution status at the start
        self._clear_execution_status()
        # A node's cancellation flag is only cleared by BaseNode.clear_node(), which the
        # flow's cancel path does not reach for a node cancelled mid-resolution — so the
        # flag outlives the run it belonged to. Left set, it would make the poll loop
        # cancel the generation this run is about to submit. A cancellation that really
        # applies to this run is requested after the run starts and also cancels the
        # asyncio task, which the poll loop's CancelledError path handles.
        self.clear_cancellation()
        self._hosted_artifact_lists.clear()
        self._direct_download_results.clear()
        self.parameter_output_values["generation_id"] = ""
        self.parameter_output_values["generation_status"] = ""

        try:
            self._prepare_user_auth_info()
            api_key = self._validate_api_key()
            submit_headers = await build_griptape_cloud_headers_async(api_key, attribution=True)
            # Built separately rather than reused: polling and cancelling spend nothing, so
            # there is nothing for them to attribute. Free to build -- `attribution=False`
            # skips the engine round trip that the attributed build pays for.
            poll_headers = await build_griptape_cloud_headers_async(api_key, attribution=False)
        except ValueError as e:
            self._handle_api_key_validation_error(e)
            return

        try:
            generation_id = await self._begin_generation(submit_headers)
            if not generation_id:
                return

            if not await self._poll_generation_status(generation_id, poll_headers):
                return

            # Fetch and parse result
            result_json = await self._fetch_generation_result(generation_id)
        except BudgetExceededError as e:
            self._handle_budget_halt(e)
            return
        except GenerationFailedError as e:
            self._handle_generation_failed(e)
            return
        except GenerationIncompleteError as e:
            self._handle_failure_exception(e)
            return
        if not result_json:
            return

        # Store provider_response if output parameter exists
        if "provider_response" in self.parameter_output_values:
            self.parameter_output_values["provider_response"] = result_json

        # Parse model-specific result. A subclass that can't use the result reports it with
        # _set_status_results instead of raising, so check for that too.
        self._execution_succeeded = None
        wait_token = _waits_for_hosted_media.set(True)
        try:
            await self._parse_result(result_json, generation_id)
        except Exception as e:
            self._handle_result_parsing_error(e)
            return
        finally:
            _waits_for_hosted_media.reset(wait_token)
        if self._execution_succeeded is False:
            self._handle_failure_exception(
                GenerationIncompleteError(self._failure_details(), fields=error_fields(generation_id=generation_id))
            )

    def _on_refresh_clicked(self, _button: Any, _details: Any) -> None:
        """Sync entry point for the Refresh button — bridges into the async refresh flow.

        Button.on_click_callback is invoked synchronously from a thread that may already
        have a running event loop, so we run the coroutine on a dedicated worker thread
        with its own fresh loop to avoid `RuntimeError: This event loop is already running`.
        """

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(self._refresh_async())
            finally:
                loop.close()

        thread = threading.Thread(target=_runner, name=f"{self.name}-refresh", daemon=True)
        thread.start()
        thread.join()

    async def _fetch_status_for_refresh(self, generation_id: str, headers: dict[str, str]) -> dict[str, Any] | None:
        """Single GET against the generations status endpoint for the Refresh flow.

        Sets failure status and returns None on HTTP/transport errors.
        """
        get_url = urljoin(self._proxy_base, f"generations/{generation_id}")
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(get_url, headers=headers, timeout=60)
                response.raise_for_status()
                return response.json()
        except httpx.HTTPStatusError as e:
            halt = self._budget_halt_for(e)
            if halt is not None:
                self._set_status_results(was_successful=False, result_details=str(halt))
                return None
            self._set_status_results(
                was_successful=False,
                result_details=f"Failed to fetch status for `{generation_id}`: HTTP {e.response.status_code}",
            )
        except Exception as e:
            self._set_status_results(
                was_successful=False,
                result_details=f"Failed to fetch status for `{generation_id}`: {e}",
            )
        return None

    async def _refresh_completed(self, generation_id: str) -> None:
        """Fetch and parse the result onto the node.

        Refresh is a button press, not a run, so a budget halt is shown on the node rather than
        raised; there is no flow to stop.
        """
        try:
            result_json = await self._fetch_generation_result(generation_id)
        except BudgetExceededError as e:
            self._set_status_results(was_successful=False, result_details=str(e))
            return
        except GenerationIncompleteError:
            # The fetch has already put its reason in the node's status.
            return

        if not result_json:
            self._set_status_results(
                was_successful=False,
                result_details=f"Generation `{generation_id}` is COMPLETED, but fetching the result failed. See node logs.",
            )
            return
        if "provider_response" in self.parameter_output_values:
            self.parameter_output_values["provider_response"] = result_json
        # Reset before parsing so a prior run's leftover True/False cannot leak into
        # this decision; _parse_result reports its own failure (e.g. media it could
        # not retrieve) and that must not be overwritten with a success below.
        self._execution_succeeded = None
        try:
            await self._parse_result(result_json, generation_id)
        except Exception as e:
            self._handle_result_parsing_error(e)
            self._set_status_results(
                was_successful=False,
                result_details=f"Generation `{generation_id}` completed, but parsing the result failed: {e}",
            )
            return
        if self._execution_succeeded is False:
            return
        self._set_status_results(
            was_successful=True,
            result_details=f"Refreshed: generation `{generation_id}` completed and result was retrieved.",
        )

    def _refresh_render_status(self, generation_id: str, status: str, status_json: dict[str, Any]) -> None:
        """Update result_details for non-completed states."""
        if status in (STATUS_FAILED, STATUS_ERRORED):
            error_message = self._provider_failure_message(
                self._extract_error_message(status_json), "The provider gave no reason."
            )
            self._set_status_results(
                was_successful=False,
                result_details=f"Generation `{generation_id}` ended with status {status}.\n\n{error_message}",
            )
            return

        if status == STATUS_CANCELLED:
            status_detail = status_json.get("status_detail", {})
            details = ""
            if isinstance(status_detail, dict):
                details = status_detail.get("details") or ""
            body = (
                f"Generation `{generation_id}` was cancelled.\n\n{details}"
                if details
                else f"Generation `{generation_id}` was cancelled."
            )
            self._set_status_results(was_successful=False, result_details=body)
            return

        # QUEUED / RUNNING / unknown — still in flight
        self._set_status_results(
            was_successful=False,
            result_details=(
                f"Generation `{generation_id}` is still in progress (status: {status}). "
                f"Click the refresh icon again to re-check."
            ),
        )

    async def _refresh_async(self) -> None:
        """Re-check the generation status and pull the result if it has completed.

        A single GET to /generations/{id}; never re-enters the polling loop.
        """
        generation_id = (self.parameter_output_values.get("generation_id") or "").strip()
        if not generation_id:
            self._set_status_results(
                was_successful=False,
                result_details="No generation ID is available on this node yet. Run the node first to submit a generation.",
            )
            return

        # Artifact URLs are short-lived, so a Refresh lists them again rather than
        # reusing what an earlier run or Refresh saw.
        self._hosted_artifact_lists.clear()
        self._direct_download_results.clear()

        try:
            api_key = self._validate_api_key()
        except ValueError as e:
            self._set_status_results(was_successful=False, result_details=f"Cannot refresh: {e}")
            return

        # Re-reads a generation already paid for, so there is no fresh spend to attribute.
        headers = await build_griptape_cloud_headers_async(api_key, attribution=False)
        status_json = await self._fetch_status_for_refresh(generation_id, headers)
        if status_json is None:
            return

        status = status_json.get("status", "unknown")
        self.parameter_output_values["generation_status"] = status

        if status == STATUS_COMPLETED:
            await self._refresh_completed(generation_id)
            return

        self._refresh_render_status(generation_id, status, status_json)

    async def aprocess(self) -> None:
        """Async processing entry point."""
        await self._process_generation()

    async def _hosted_artifacts(self, generation_id: str) -> list[HostedArtifact]:
        """List the media the proxy hosts for a generation, in index order.

        Args:
            generation_id: The generation to list artifacts for.

        Returns:
            The hosted artifacts, empty when the proxy hosted none.

        Raises:
            HostedArtifactError: If the list cannot be read.
            ValueError: If no credential is available to authenticate the read.
        """
        cached = self._hosted_artifact_lists.get(generation_id)
        if cached is not None:
            return cached

        if self._direct_download_enabled():
            artifacts = await self._direct_download_artifacts(generation_id)
            self._hosted_artifact_lists[generation_id] = artifacts
            return artifacts

        artifacts = await fetch_hosted_artifacts(self._proxy_base, generation_id, self._validate_api_key())
        self._hosted_artifact_lists[generation_id] = artifacts
        self._log(f"Generation {generation_id} has {len(artifacts)} hosted artifact(s)")
        return artifacts

    async def _direct_download_artifacts(self, generation_id: str) -> list[HostedArtifact]:
        """Build the artifact list from the completed result's provider URLs (direct-download mode)."""
        result_json = self._direct_download_results.get(generation_id)
        if result_json is None:
            result_json = await self._fetch_generation_result(generation_id)
        if not result_json:
            msg = f"Generation {generation_id} has no result to read provider download links from."
            raise HostedArtifactError(msg)
        artifacts = [
            HostedArtifact(index=index, kind=str(kind), url=url, direct=True)
            for index, (kind, url) in enumerate(self._direct_download_result_urls(result_json))
        ]
        self._log(f"Generation {generation_id} has {len(artifacts)} direct-download artifact(s)")
        return artifacts

    async def _provider_fallback_artifact(
        self, generation_id: str, *, kind: str | None, position: int
    ) -> HostedArtifact | None:
        """The provider's own URL for an artifact the proxy did not host, or None if there is none."""
        try:
            candidates = await self._direct_download_artifacts(generation_id)
        except Exception as e:
            self._log(f"Could not read provider download links from the result: {e}")
            return None
        matching = [artifact for artifact in candidates if kind is None or artifact.kind == kind]
        return matching[position] if position < len(matching) else None

    async def _hosted_artifact(
        self, generation_id: str, *, kind: str | None = None, position: int = 0
    ) -> HostedArtifact:
        """The nth hosted artifact of a kind, in the order the provider reported them.

        Args:
            generation_id: The generation to read from.
            kind: An ``ArtifactKind`` to filter by, or None for any kind.
            position: Which matching artifact to take, 0 for the first. Must be
                nonnegative.

        Returns:
            The matching artifact.

        Raises:
            HostedArtifactUnavailableError: If no such artifact is hosted yet.
            HostedArtifactError: If the artifact can't be located for any other reason,
                or if position is negative.
            ValueError: If no credential is available to authenticate the read.
        """
        if position < 0:
            msg = f"position must be nonnegative, got {position}."
            raise HostedArtifactError(msg)

        artifacts = await self._hosted_artifacts(generation_id)
        matching = [artifact for artifact in artifacts if kind is None or artifact.kind == kind]
        if position < len(matching):
            return matching[position]

        wanted = f"{kind} artifact" if kind else "artifact"
        if self._has_result_url_mapping() and not self._direct_download_enabled():
            fallback = await self._provider_fallback_artifact(generation_id, kind=kind, position=position)
            if fallback is not None:
                logger.warning(
                    "Generation %s hosts no %s at position %d, so it was fetched straight from the provider "
                    "because Griptape Cloud didn't host it.",
                    generation_id,
                    wanted,
                    position,
                )
                return fallback

        hosted = ", ".join(f"{artifact.index}:{artifact.kind}" for artifact in artifacts) or "none"
        msg = f"Generation {generation_id} hosts no {wanted} at position {position} (hosted artifacts: {hosted})."
        # Direct-download links come from the finished result, so a missing one stays missing.
        error_type = HostedArtifactError if self._direct_download_enabled() else HostedArtifactUnavailableError
        raise error_type(msg)

    def _artifact_request(self, artifact: HostedArtifact) -> tuple[dict[str, str] | None, bool]:
        """The ``(headers, follow_redirects)`` to download ``artifact`` with.

        A provider URL never receives the Griptape API key, so it gets no headers and redirects are
        followed. A proxy-hosted URL gets the credential it needs and redirects are not followed, so
        that credential never leaves the proxy's host.
        """
        if artifact.direct:
            return None, True
        return artifact_download_headers(artifact.url, self._validate_api_key(), self._proxy_base), False

    async def _download_artifact(self, artifact: HostedArtifact) -> bytes:
        """Download one hosted artifact's bytes."""
        headers, follow_redirects = self._artifact_request(artifact)
        return await self._download_bytes_from_url(artifact.url, headers=headers, follow_redirects=follow_redirects)

    async def _load_generated_media(self, generation_id: str, *, kind: str | None = None, position: int = 0) -> bytes:
        """Download one piece of the generation's hosted media.

        For nodes that need the bytes themselves, e.g. to name several files or to
        feed the media into something other than the node's output file. Nodes that
        just save media to their output file use ``_save_generated_media``.

        Raises:
            HostedArtifactError: If no such artifact is hosted.
            ValueError: If no credential is available to authenticate the download.
            httpx.HTTPError: If the download fails.
        """
        artifact = await self._hosted_artifact(generation_id, kind=kind, position=position)
        self._log(f"Downloading hosted artifact {artifact.index} ({artifact.kind}) of generation {generation_id}")
        return await self._download_artifact(artifact)

    async def _save_generated_media(
        self,
        generation_id: str,
        output_param: str,
        artifact_factory: Callable[[str, str], Any],
        *,
        kind: str | None = None,
        position: int = 0,
        media_kind: str = "video",
        action: str = "generated",
        output_file: ProjectFileParameter | None = None,
    ) -> bool:
        """Save one piece of the generation's hosted media to project storage.

        On success sets ``output_param`` to the artifact ``artifact_factory``
        produces and reports success. On a retrieval or write failure clears that
        parameter and reports failure. A run first keeps starting new attempts for
        ``HOSTED_MEDIA_WAIT_SECONDS``. A generation that completed (and was billed)
        upstream but whose media cannot be retrieved is a failure, not a success.
        A failure in ``artifact_factory`` itself is not caught here and propagates
        to the caller.

        Args:
            generation_id: The generation whose media to save.
            output_param: Name of the output parameter to set with the saved artifact.
            artifact_factory: Callable taking (value, name) and returning a ``*UrlArtifact``.
            kind: An ``ArtifactKind`` to filter by, or None for any kind.
            position: Which matching artifact to take, 0 for the first.
            media_kind: Human-readable media type for log and status messages.
            action: Past-tense verb describing what the node produced (e.g. "generated",
                "edited", "extended"), used in the success message.
            output_file: The project file destination to save to, for nodes with more than
                one saved output. Defaults to the node's ``_output_file``.

        Returns:
            Whether the media was saved. Callers that report their own status only do
            so when this is True, so a failure here is not overwritten by a success.

        Raises:
            Exception: If ``artifact_factory`` raises.
        """
        refresh_hint = (
            "Click the refresh icon on 'generation_status' to try again. Running the node again "
            "starts a new generation, which is billed separately."
        )
        try:
            saved = await self._retrieve_generated_media(
                generation_id, kind=kind, position=position, output_file=output_file
            )
        except asyncio.CancelledError:
            self._set_safe_defaults()
            # Some nodes' safe defaults clear the ID, which Refresh reads.
            self.parameter_output_values["generation_id"] = generation_id
            self._set_status_results(
                was_successful=False,
                result_details=(
                    f"The generation finished, but the run was cancelled before the {media_kind} was saved."
                    f"\n\n{refresh_hint}"
                ),
            )
            raise
        except Exception as e:
            self.parameter_output_values[output_param] = None
            self._set_status_results(
                was_successful=False,
                result_details=(
                    f"The generation finished, but the {media_kind} could not be retrieved: {e}\n\n{refresh_hint}"
                ),
            )
            return False

        self.parameter_output_values[output_param] = artifact_factory(saved.location, saved.name)
        logger.info("%s saved %s as %s", self.name, media_kind, saved.name)
        self._set_status_results(
            was_successful=True,
            result_details=f"{media_kind.capitalize()} {action} successfully and saved as {saved.name}.",
        )
        return True

    async def _retrieve_generated_media(
        self, generation_id: str, *, kind: str | None, position: int, output_file: ProjectFileParameter | None
    ) -> File:
        """Locate and save one hosted artifact, retrying during a run while it is unavailable.

        Raises:
            Exception: If the media can't be saved and retrying can't help, or the wait ran out.
        """
        deadline = time.monotonic() + HOSTED_MEDIA_WAIT_SECONDS
        delay = HOSTED_MEDIA_RETRY_INITIAL_DELAY_SECONDS
        while True:
            try:
                artifact = await self._hosted_artifact(generation_id, kind=kind, position=position)
                return await self._save_artifact_to_project(artifact, generation_id, output_file=output_file)
            except Exception as e:
                if (
                    not _waits_for_hosted_media.get()
                    or not self._is_transient_media_error(e)
                    or self.is_cancellation_requested
                    or time.monotonic() + delay > deadline
                ):
                    raise
                self._log(f"Media of generation {generation_id} is not available, retrying in {delay}s: {e}")
            await asyncio.sleep(delay)
            delay = min(delay * 2, HOSTED_MEDIA_RETRY_MAX_DELAY_SECONDS)
            # List again: the media may be hosted by now, and an artifact URL is short-lived.
            self._hosted_artifact_lists.pop(generation_id, None)

    @staticmethod
    def _is_transient_media_error(error: Exception) -> bool:
        """Whether retrieving the media again later could succeed."""
        if isinstance(error, httpx.HTTPStatusError):
            return error.response.is_server_error
        return isinstance(error, HostedArtifactUnavailableError | httpx.TransportError)

    async def _save_artifact_to_project(
        self, artifact: HostedArtifact, generation_id: str, *, output_file: ProjectFileParameter | None = None
    ) -> File:
        """Save one resolved artifact to a project destination and return the saved file.

        Sets no status and no output parameter, so a node saving several outputs can report the
        combined result itself. Provider-URL artifacts, and every output of a node that supports
        direct download, are streamed, never buffered.

        Raises:
            Exception: If the download or the write fails.
        """
        if artifact.direct or self.SUPPORTS_DIRECT_DOWNLOAD:
            # Provider URLs, and any output of a node that supports direct download, can be
            # gigabytes up to the hosting cap: never buffer them.
            return await self._stream_artifact_to_project(artifact, generation_id, output_file=output_file)
        self._log(f"Downloading hosted artifact {artifact.index} ({artifact.kind}) of generation {generation_id}")
        media_bytes = await self._download_artifact(artifact)
        dest = (output_file or self._output_file).build_file()
        return await dest.awrite_bytes(media_bytes)

    async def _stream_artifact_to_project(
        self, artifact: HostedArtifact, generation_id: str, *, output_file: ProjectFileParameter | None = None
    ) -> File:
        """Stream one artifact straight into the project's output directory.

        Outputs here can be multiple gigabytes, so the bytes are never held in memory and the
        blocking disk work runs in threads. The download is streamed into a hidden temporary
        sibling of the final file, in the destination directory and never ``$TMPDIR``: that is
        one write, no copy across volumes, and no RAM-backed tmpfs. The sibling is then moved
        into place with ``os.replace``:

        - If the destination's policy is OVERWRITE and the target exists, it replaces the target,
          so the old output survives any failed download.
        - Otherwise the destination is claimed first with an empty ``awrite_bytes``, which applies
          the destination's own policy exactly as a hosted save does (CREATE_NEW picks the next
          free index, FAIL refuses an existing file) and returns the macro-form location. The
          sibling replaces that placeholder, which is removed on any failure.

        The policy is read from the destination's private ``_existing_file_policy`` because the
        engine exposes no public accessor; if it is absent the claim path is used.

        Limitation: the engine only sniffs non-empty content, so its write-time vetting, codec
        checks and extension coercion are bypassed for these downloads. The file keeps the
        destination's extension as named.

        ``output_file`` selects the destination parameter, defaulting to ``self._output_file``.
        """
        source = "provider" if artifact.direct else "hosted"
        self._log(f"Streaming {source} artifact {artifact.index} ({artifact.kind}) of generation {generation_id}")
        headers, follow_redirects = self._artifact_request(artifact)
        dest = (output_file or self._output_file).build_file()
        if getattr(dest, "_existing_file_policy", None) == ExistingFilePolicy.OVERWRITE:
            target = Path(dest.resolve())
            if target.exists():
                await self._download_into_place(
                    artifact.url, target, headers=headers, follow_redirects=follow_redirects
                )
                return self._macro_form(dest, target)
        reserved = await dest.awrite_bytes(b"")
        reserved_path = Path(reserved.resolve())
        try:
            await self._download_into_place(
                artifact.url, reserved_path, headers=headers, follow_redirects=follow_redirects
            )
        except BaseException:
            # The placeholder is the empty file claimed just above, so removing it loses nothing.
            reserved_path.unlink(missing_ok=True)
            raise
        return reserved

    @staticmethod
    def _macro_form(dest: Any, target: Path) -> File:
        mapper = getattr(dest, "_map_to_macro_file", None)
        return mapper(File(str(target))) if mapper is not None else File(str(target))

    @staticmethod
    async def _download_into_place(
        url: str, target: Path, *, headers: dict[str, str] | None = None, follow_redirects: bool = True
    ) -> None:
        """Download ``url`` into a hidden sibling of ``target``, then ``os.replace`` it over ``target``.

        The sibling is named like the engine's ``atomic_write_bytes`` scratch file: dot-prefixed,
        self-identifying, and ending in a fixed ``.partial`` so extension globs never match it
        mid-download. It is removed on any failure, leaving ``target`` untouched.
        """
        partial = target.parent / f".gtn-download-partial-{uuid.uuid4().hex}{target.suffix}.partial"
        try:
            await GriptapeProxyNode._download_url_to_file(
                url, partial, headers=headers, follow_redirects=follow_redirects
            )
            await asyncio.to_thread(os.replace, partial, target)
        finally:
            partial.unlink(missing_ok=True)

    @staticmethod
    async def _download_with_retry[T](url: str, attempt_download: Callable[[], Awaitable[T]]) -> T:
        """Run ``attempt_download`` up to twice, retrying once on transient failures.

        Transient failures (timeouts, connection errors, and 5xx responses) are retried a single
        time after a short delay. Permanent failures (3xx/4xx, e.g. an expired or missing provider
        URL) are raised immediately, since retrying cannot help.

        A raised HTTP status error carries the URL's scheme, host, and path but not its query
        string: a presigned artifact URL carries its credential there, and
        ``Response.raise_for_status()`` otherwise bakes the full URL, credential included, into
        the message callers log and show the user.
        """
        parsed_url = urlparse(url)
        redacted_url = f"{parsed_url.scheme}://{parsed_url.netloc}{parsed_url.path}"
        attempts = 2
        for attempt in range(1, attempts + 1):
            try:
                return await attempt_download()
            except httpx.HTTPStatusError as e:
                is_client_error = HTTP_REDIRECT_MIN <= e.response.status_code < HTTP_CLIENT_ERROR_MAX
                if is_client_error or attempt >= attempts:
                    msg = f"Download failed: HTTP {e.response.status_code} for {redacted_url}"
                    raise httpx.HTTPStatusError(msg, request=e.request, response=e.response) from e
            except (httpx.TimeoutException, httpx.TransportError):
                if attempt >= attempts:
                    raise
            await asyncio.sleep(DOWNLOAD_RETRY_DELAY_SECONDS)

        # Unreachable: the loop either returns or raises on the final attempt.
        msg = f"Failed to download from {redacted_url}"
        raise httpx.HTTPError(msg)

    @staticmethod
    async def _download_url_to_file(
        url: str, path: Path, *, headers: dict[str, str] | None = None, follow_redirects: bool = True
    ) -> None:
        """Stream a URL to ``path`` in chunks, retrying once on transient failures.

        Same retry and URL-redaction behaviour as ``_download_bytes_from_url``. Pass no ``headers``
        for provider URLs so no credential follows a redirect, and no redirects with ``headers``.
        """
        timeout = httpx.Timeout(30.0, read=300.0)

        async def attempt() -> None:
            async with (
                httpx.AsyncClient() as client,
                client.stream("GET", url, headers=headers, timeout=timeout, follow_redirects=follow_redirects) as resp,
            ):
                resp.raise_for_status()
                with path.open("wb") as f:
                    async for chunk in resp.aiter_bytes(DOWNLOAD_STREAM_CHUNK_BYTES):
                        await asyncio.to_thread(f.write, chunk)

        await GriptapeProxyNode._download_with_retry(url, attempt)

    @staticmethod
    async def _download_bytes_from_url(
        url: str, *, headers: dict[str, str] | None = None, follow_redirects: bool = False
    ) -> bytes:
        """Download bytes from a URL, retrying once on transient failures.

        Transient failures (timeouts, connection errors, and 5xx responses) are
        retried a single time after a short delay. Permanent failures (4xx, e.g.
        an expired or missing provider URL) are raised immediately, since
        retrying cannot help.

        A raised HTTP status error carries the URL's scheme, host, and path but
        not its query string: a presigned artifact URL carries its credential
        there, and ``Response.raise_for_status()`` otherwise bakes the full URL,
        credential included, into the message callers log and show the user.

        Args:
            url: The URL to download from
            headers: Optional request headers, e.g. the credential a proxy-hosted
                artifact URL needs.
            follow_redirects: Follow HTTP redirects. Only direct provider downloads set this.

        Returns:
            bytes: The downloaded bytes.

        Raises:
            httpx.HTTPError: If the download fails (after a retry for transient errors).
        """
        # Passed only when asked for, so hosted downloads make exactly the call they always did.
        extra: dict[str, Any] = {"follow_redirects": True} if follow_redirects else {}

        async def attempt() -> bytes:
            async with httpx.AsyncClient() as client:
                resp = await client.get(url, headers=headers, timeout=120, **extra)
                resp.raise_for_status()
                return resp.content

        return await GriptapeProxyNode._download_with_retry(url, attempt)
