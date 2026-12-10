from __future__ import annotations

import json
from typing import Any, ClassVar

from griptape.artifacts.video_url_artifact import VideoUrlArtifact
from griptape_nodes.exe_types.core_types import NodeError, Parameter, ParameterGroup, ParameterMode
from griptape_nodes.exe_types.param_components.model_access_component import ModelAccessComponent
from griptape_nodes.exe_types.param_components.project_file_parameter import ProjectFileParameter
from griptape_nodes.exe_types.param_types.parameter_bool import ParameterBool
from griptape_nodes.exe_types.param_types.parameter_dict import ParameterDict
from griptape_nodes.exe_types.param_types.parameter_image import ParameterImage
from griptape_nodes.exe_types.param_types.parameter_int import ParameterInt
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.exe_types.param_types.parameter_video import ParameterVideo
from griptape_nodes.traits.options import Options

from griptape_nodes_library.media import (
    coerce_media_url_or_data_uri,
    is_public_https_domain_url,
    prepare_media_data_uri,
)
from griptape_nodes_library.proxy import ArtifactKind, GriptapeProxyNode
from griptape_nodes_library.video.ltx_video_vfx_base import (
    MAX_IMAGE_DATA_URI_SIZE_BYTES,
    MAX_IMAGE_FILE_SIZE_BYTES,
    LTXVideoVfxBase,
)
from griptape_nodes_library.video.public_video_url_mixin import PublicVideoUrlMixin, decoded_data_uri_size

__all__ = ["LTXImageToVideoGeneration"]

# Migrates values saved before the dropdown stored the provider's own model id: old
# display labels and catalog keys.
LEGACY_MODEL_VALUES = {
    "LTX 2 Fast": "ltx-2-fast",
    "LTX 2 Pro": "ltx-2-pro",
    "LTX 2.3 Fast": "ltx-2-3-fast",
    "LTX 2.3 Pro": "ltx-2-3-pro",
    "LTX 2.5 Fast": "ltx-2-5-fast",
    "LTX 2.5 Pro": "ltx-2-5-pro",
    "gtc_ltx_2_3_fast": "ltx-2-3-fast",
    "gtc_ltx_2_3_pro": "ltx-2-3-pro",
    "gtc_ltx_2_fast": "ltx-2-fast",
    "gtc_ltx_2_pro": "ltx-2-pro",
}

# Camera motion options
CAMERA_MOTION_OPTIONS = [
    "static",
    "dolly_in",
    "dolly_out",
    "dolly_left",
    "dolly_right",
    "jib_up",
    "jib_down",
    "focus_shift",
]

MB = 1024 * 1024


class LTXImageToVideoGeneration(PublicVideoUrlMixin, GriptapeProxyNode):
    """Generate a video from an image using LTX AI models via Griptape Cloud model proxy.

    Inputs:
        - image (ImageArtifact|ImageUrlArtifact|str): Input image (required; uploaded to a public URL, else sent as a data URI)
        - last_frame (ImageArtifact|ImageUrlArtifact|str): Optional last frame image to interpolate toward
        - prompt (str): Text prompt for video generation (required)
        - model (str): Model to use (LTX 2 Pro, LTX 2 Fast, LTX 2.3 Pro, LTX 2.3 Fast, LTX 2.5 Pro, or LTX 2.5 Fast)
        - resolution (str): Video resolution (model-dependent, 1280x720 up to 3840x2160, landscape or portrait)
        - duration (int): Video length in seconds
        - fps (int): Frames per second (default: 25)
        - camera_motion (str): Camera movement type (default: static)
        - generate_audio (bool): Generate audio with the video (default: true)

    Outputs:
        - generation_id (str): Griptape Cloud generation id
        - provider_response (dict): Response from API (latest polling response)
        - video_url (VideoUrlArtifact): Saved static video URL
        - was_successful (bool): Whether the generation succeeded
        - result_details (str): Details about the generation result or error
    """

    SERVICE_NAME = "Griptape"
    API_KEY_NAME = "GT_CLOUD_API_KEY"
    DEFAULT_MAX_ATTEMPTS = 240

    FAST_MODEL_CAPABILITIES: ClassVar[dict[str, Any]] = {
        "resolutions": {
            "1920x1080": {
                "fps": {25: [6, 8, 10, 12, 14, 16, 18, 20], 50: [6, 8, 10]},
            },
            "2560x1440": {
                "fps": {25: [6, 8, 10], 50: [6, 8, 10]},
            },
            "3840x2160": {
                "fps": {25: [6, 8, 10], 50: [6, 8, 10]},
            },
        }
    }

    PRO_MODEL_CAPABILITIES: ClassVar[dict[str, Any]] = {
        "resolutions": {
            "1920x1080": {
                "fps": {25: [6, 8, 10], 50: [6, 8, 10]},
            },
            "2560x1440": {
                "fps": {25: [6, 8, 10], 50: [6, 8, 10]},
            },
            "3840x2160": {
                "fps": {25: [6, 8, 10], 50: [6, 8, 10]},
            },
        }
    }

    # LTX 2.5 inverts the tiers: Fast reaches 1440p/4K and long durations, Pro caps at 1080p
    FAST_2_5_MODEL_CAPABILITIES: ClassVar[dict[str, Any]] = {
        "resolutions": {
            "1920x1080": {
                "fps": {
                    24: [6, 8, 10, 12, 14, 16, 18, 20],
                    25: [6, 8, 10, 12, 14, 16, 18, 20],
                    48: [6, 8, 10],
                    50: [6, 8, 10],
                },
            },
            "1080x1920": {
                "fps": {
                    24: [6, 8, 10, 12, 14, 16, 18, 20],
                    25: [6, 8, 10, 12, 14, 16, 18, 20],
                    48: [6, 8, 10],
                    50: [6, 8, 10],
                },
            },
            "1280x720": {
                "fps": {
                    24: [6, 8, 10, 12, 14, 16, 18, 20],
                    25: [6, 8, 10, 12, 14, 16, 18, 20],
                    48: [6, 8, 10],
                    50: [6, 8, 10],
                },
            },
            "720x1280": {
                "fps": {
                    24: [6, 8, 10, 12, 14, 16, 18, 20],
                    25: [6, 8, 10, 12, 14, 16, 18, 20],
                    48: [6, 8, 10],
                    50: [6, 8, 10],
                },
            },
            "2560x1440": {
                "fps": {24: [6, 8, 10], 25: [6, 8, 10], 48: [6, 8, 10], 50: [6, 8, 10]},
            },
            "1440x2560": {
                "fps": {24: [6, 8, 10], 25: [6, 8, 10], 48: [6, 8, 10], 50: [6, 8, 10]},
            },
            "3840x2160": {
                "fps": {24: [6, 8, 10], 25: [6, 8, 10], 48: [6, 8, 10], 50: [6, 8, 10]},
            },
            "2160x3840": {
                "fps": {24: [6, 8, 10], 25: [6, 8, 10], 48: [6, 8, 10], 50: [6, 8, 10]},
            },
        }
    }

    PRO_2_5_MODEL_CAPABILITIES: ClassVar[dict[str, Any]] = {
        "resolutions": {
            "1920x1080": {
                "fps": {24: [6, 8, 10], 25: [6, 8, 10], 50: [6, 8, 10]},
            },
            "1080x1920": {
                "fps": {24: [6, 8, 10], 25: [6, 8, 10], 50: [6, 8, 10]},
            },
            "1280x720": {
                "fps": {24: [6, 8, 10], 25: [6, 8, 10], 50: [6, 8, 10]},
            },
            "720x1280": {
                "fps": {24: [6, 8, 10], 25: [6, 8, 10], 50: [6, 8, 10]},
            },
        }
    }

    # Model capability definitions
    MODEL_CAPABILITIES: ClassVar[dict[str, Any]] = {
        "ltx-2-fast": FAST_MODEL_CAPABILITIES,
        "ltx-2-3-fast": FAST_MODEL_CAPABILITIES,
        "ltx-2-pro": PRO_MODEL_CAPABILITIES,
        "ltx-2-3-pro": PRO_MODEL_CAPABILITIES,
        "ltx-2-5-fast": FAST_2_5_MODEL_CAPABILITIES,
        "ltx-2-5-pro": PRO_2_5_MODEL_CAPABILITIES,
    }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        # INPUTS / PROPERTIES
        model_param = ParameterString(
            name="model",
            default_value="ltx-2-5-fast",
            tooltip="Model to use for video generation",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
        )
        self.add_parameter(model_param)
        # License-policy dropdown: the component adds Options + refresh Button traits and
        # marks the models the license denies; the proxy base refuses a denied selection.
        self._model_access = ModelAccessComponent(
            node=self,
            parameter=model_param,
            model_choices=["ltx-2-pro", "ltx-2-fast", "ltx-2-3-pro", "ltx-2-3-fast", "ltx-2-5-pro", "ltx-2-5-fast"],
            default_model="ltx-2-5-fast",
            deprecated_values=LEGACY_MODEL_VALUES,
        )
        self.add_parameter(
            ParameterString(
                name="prompt",
                tooltip="Text prompt for video generation",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={
                    "multiline": True,
                    "placeholder_text": "Describe the video...",
                },
            )
        )

        self.add_parameter(
            ParameterImage(
                name="image",
                tooltip="Input image for video generation (required). Accepts ImageArtifact, ImageUrlArtifact, URL, or Base64.",
                allowed_modes={ParameterMode.INPUT},
                hide_property=True,
                ui_options={"display_name": "Input Image"},
            )
        )

        self.add_parameter(
            ParameterImage(
                name="last_frame",
                tooltip="Optional last frame image; the video interpolates from the input image to this frame. Accepts ImageArtifact, ImageUrlArtifact, URL, or Base64.",
                allowed_modes={ParameterMode.INPUT},
                hide_property=True,
                ui_options={"display_name": "Last Frame Image"},
            )
        )

        with ParameterGroup(name="Generation Settings") as gen_settings_group:
            ParameterString(
                name="resolution",
                default_value="1920x1080",
                tooltip="Video resolution",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={
                    Options(
                        choices=[
                            "1920x1080",
                            "2560x1440",
                            "3840x2160",
                            "1280x720",
                            "720x1280",
                            "1080x1920",
                            "1440x2560",
                            "2160x3840",
                        ]
                    )
                },
            )

            ParameterInt(
                name="duration",
                default_value=6,
                tooltip="Video length in seconds",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=[6, 8, 10, 12, 14, 16, 18, 20])},
            )

            ParameterInt(
                name="fps",
                default_value=25,
                tooltip="Frames per second",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=[24, 25, 48, 50])},
            )

            ParameterString(
                name="camera_motion",
                default_value="static",
                tooltip="Camera movement type",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=CAMERA_MOTION_OPTIONS)},
            )

            ParameterBool(
                name="generate_audio",
                default_value=True,
                tooltip="Generate audio with the video",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )

        self.add_node_element(gen_settings_group)

        # OUTPUTS
        self.add_parameter(
            ParameterDict(
                name="provider_response",
                tooltip="Verbatim response from API (latest polling response)",
                allowed_modes={ParameterMode.OUTPUT},
                hide_property=True,
                hide=True,
            )
        )

        self.add_parameter(
            ParameterVideo(
                name="video_url",
                tooltip="Saved video as URL artifact for downstream display",
                allowed_modes={ParameterMode.OUTPUT, ParameterMode.PROPERTY},
                settable=False,
                ui_options={"pulse_on_run": True},
            )
        )

        self._output_file = ProjectFileParameter(
            node=self,
            name="output_file",
            default_filename="ltx_image_video.mp4",
        )
        self._output_file.add_parameter()

        # Create status parameters for success/failure tracking
        self._create_status_parameters(
            result_details_tooltip="Details about the video generation result or any errors",
            result_details_placeholder="Generation status and details will appear here.",
            parameter_group_initially_collapsed=True,
        )

        # Set initial parameter visibility based on default model
        self._update_parameter_visibility_for_model("ltx-2-fast")

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        """Handle parameter value changes to show/hide dependent parameters."""
        super().after_value_set(parameter, value)

        # Update parameter options when model, resolution, or fps changes
        if parameter.name in ("model", "resolution", "fps"):
            model_name = self.get_parameter_value("model") or "ltx-2-fast"
            self._update_parameter_visibility_for_model(model_name)

    def _update_parameter_visibility_for_model(self, model_name: str) -> None:
        """Update parameter visibility and options based on selected model."""
        model_id = model_name
        capabilities = self.MODEL_CAPABILITIES.get(model_id, {})

        # Get available resolutions
        available_resolutions = list(capabilities.get("resolutions", {}).keys())

        # Update resolution options
        resolution_param = self.get_parameter_by_name("resolution")
        if resolution_param and available_resolutions:
            current_resolution = self.get_parameter_value("resolution")
            if current_resolution not in available_resolutions:
                self.set_parameter_value("resolution", available_resolutions[0])

        # Update duration options dynamically based on model, resolution, and fps
        duration_param = self.get_parameter_by_name("duration")
        if duration_param:
            current_resolution = self.get_parameter_value("resolution") or "1920x1080"
            current_fps = self.get_parameter_value("fps") or 25
            resolution_config = capabilities.get("resolutions", {}).get(current_resolution, {})
            fps_config = resolution_config.get("fps", {})
            available_durations = fps_config.get(current_fps, [6, 8, 10])

            # Remove existing Options trait and add new one with updated choices
            existing_traits = duration_param.find_elements_by_type(Options)
            if existing_traits:
                duration_param.remove_trait(trait_type=existing_traits[0])

            # Add new Options trait with updated choices
            duration_param.add_trait(Options(choices=available_durations))

            # Validate current duration
            current_duration = self.get_parameter_value("duration")
            if current_duration not in available_durations:
                self.set_parameter_value("duration", available_durations[0])

    async def _process_generation(self) -> None:
        """Wrap generation with public-URL upload cleanup (delete scratch artifacts after run)."""
        self._reset_video_uploads()
        try:
            await super()._process_generation()
        finally:
            await self._cleanup_video_uploads()

    def _get_parameters(self) -> dict[str, Any]:
        return {
            "prompt": self.get_parameter_value("prompt") or "",
            "model": self.get_parameter_value("model") or "ltx-2-fast",
            "resolution": self.get_parameter_value("resolution") or "1920x1080",
            "duration": self.get_parameter_value("duration") or 6,
            "fps": self.get_parameter_value("fps") or 25,
            "camera_motion": self.get_parameter_value("camera_motion") or "static",
            "generate_audio": self.get_parameter_value("generate_audio")
            if self.get_parameter_value("generate_audio") is not None
            else True,
        }

    def _get_api_model_id(self) -> str:
        return f"{self._get_selected_model_id()}:image-to-video"

    def _validate_model_params(self, params: dict[str, Any]) -> str | None:
        """Validate that the model-resolution-fps-duration combination is supported."""
        model_display_name = params["model"]
        model_id = model_display_name
        resolution = params["resolution"]
        fps = params["fps"]
        duration = params["duration"]

        capabilities = self.MODEL_CAPABILITIES.get(model_id)
        if not capabilities:
            return f"Unknown model '{model_display_name}'. Pick a model from the 'Model' list."

        resolution_config = capabilities.get("resolutions", {}).get(resolution)
        if not resolution_config:
            valid_resolutions = list(capabilities.get("resolutions", {}).keys())
            return (
                f"Model {model_display_name} does not support resolution '{resolution}'. "
                f"Valid resolutions: {', '.join(valid_resolutions)}."
            )

        fps_config = resolution_config.get("fps", {})
        supported_durations = fps_config.get(fps)
        if supported_durations is None:
            valid_fps = list(fps_config.keys())
            return (
                f"Model {model_display_name} does not support {fps} FPS at resolution {resolution}. "
                f"Valid FPS values: {', '.join(map(str, valid_fps))}."
            )

        if duration not in supported_durations:
            return (
                f"Model {model_display_name} does not support duration {duration}s "
                f"at resolution {resolution} and {fps} FPS. "
                f"Valid durations: {', '.join(map(str, supported_durations))}."
            )

        return None

    async def _prepare_image_data_url_async(self, image_input: Any) -> str | None:
        """Convert image input to a base64 data URL."""
        return await prepare_media_data_uri(image_input, kind="image", node_name=self.name, fallback_mime="image/png")

    async def _resolve_image_uri(self, image_input: Any, *, label: str) -> str:
        """Return the value for an image URI field: a public URL, else a base64 data URI within LTX's limit.

        Applies the LTX VFX nodes' image checks. A public https URL passes through after a check of its
        extension. Any other image is judged by its bytes for format and size, then uploaded to Griptape
        Cloud so LTX fetches it by URL. Where the upload can't run, it is sent as a data URI, which LTX
        caps at 7 MB encoded, so a larger one is rejected before submitting.
        """
        image_value = coerce_media_url_or_data_uri(image_input, kind="image")
        if image_value and is_public_https_domain_url(image_value):
            LTXVideoVfxBase._check_image_url_extension(image_value, label=label)
            return image_value

        source = await self._prepare_image_data_url_async(image_input)
        if not source:
            msg = f"Could not read the image in '{label}'. Check that it exists and is a supported format."
            raise ValueError(msg)
        mime_type, encoded = LTXVideoVfxBase._inspect_image(source, label=label)
        data_uri = f"data:{mime_type};base64,{encoded}"

        decoded_size = decoded_data_uri_size(data_uri)
        if decoded_size > MAX_IMAGE_FILE_SIZE_BYTES:
            msg = (
                f"The image in '{label}' is {decoded_size / MB:.1f} MB, over LTX's "
                f"{MAX_IMAGE_FILE_SIZE_BYTES // MB} MB limit for images. Reduce its size or save it as JPEG and try again."
            )
            raise ValueError(msg)

        public_url = await self._upload_media_to_public_url(data_uri, kind="image")
        if public_url:
            return public_url

        if decoded_size > MAX_IMAGE_DATA_URI_SIZE_BYTES:
            msg = (
                f"The image in '{label}' is {decoded_size / MB:.1f} MB. It could not be uploaded to Griptape "
                "Cloud, so it would be sent inside the request, where LTX accepts images up to 7 MB encoded "
                f"(about {MAX_IMAGE_DATA_URI_SIZE_BYTES / MB:.1f} MB). Check your Griptape Cloud API key, "
                "or reduce its size or save it as JPEG, and try again."
            )
            raise ValueError(msg)
        return data_uri

    async def _build_payload(self) -> dict[str, Any]:
        """Build the request payload for LTX API."""
        params = self._get_parameters()

        image = self.get_parameter_value("image")
        if not image:
            msg = "Connect an image to 'Input Image'."
            raise ValueError(msg)

        if not params["prompt"].strip():
            msg = "'Prompt' is empty. Describe the video you want."
            raise ValueError(msg)

        validation_error = self._validate_model_params(params)
        if validation_error:
            raise ValueError(validation_error)

        # Map display name to model ID (without modality)
        model_id = params["model"]

        payload: dict[str, Any] = {
            "image_uri": await self._resolve_image_uri(image, label="Input Image"),
            "prompt": params["prompt"].strip(),
            "model": model_id,
            "duration": int(params["duration"]),
            "resolution": params["resolution"],
            "fps": int(params["fps"]),
            "camera_motion": params["camera_motion"],
            "generate_audio": bool(params["generate_audio"]),
        }
        last_frame = self.get_parameter_value("last_frame")
        if last_frame:
            payload["last_frame_uri"] = await self._resolve_image_uri(last_frame, label="Last Frame Image")

        return payload

    async def _parse_result(self, _result_json: dict[str, Any], generation_id: str) -> None:
        """Save the hosted video. LTX returns the media as the response body itself."""
        await self._save_generated_media(
            generation_id,
            "video_url",
            lambda v, n: VideoUrlArtifact(value=v, name=n),
            kind=ArtifactKind.VIDEO,
        )

    def _extract_error_message(self, response_json: dict[str, Any]) -> str:
        if not response_json:
            return ""

        status_detail = response_json.get("status_detail")
        if isinstance(status_detail, dict):
            error = status_detail.get("error", "")
            details = status_detail.get("details", "")

            if details and isinstance(details, str):
                try:
                    details_obj = json.loads(details)
                    if isinstance(details_obj, dict):
                        error_obj = details_obj.get("error")
                        if isinstance(error_obj, dict):
                            clean_message = error_obj.get("message")
                            if clean_message:
                                details = clean_message
                except (ValueError, json.JSONDecodeError):
                    pass

            if error and details:
                return f"{error}: {details}"
            return str(error or details or "")

        error = response_json.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error.get("type") or "")
        if isinstance(error, str):
            return error

        return ""

    def _handle_payload_build_error(self, e: Exception) -> None:
        # NodeError and ValueError messages are written for the user, so show them as they are.
        if isinstance(e, (NodeError, ValueError)):
            self._set_safe_defaults()
            self._set_status_results(was_successful=False, result_details=str(e))
            self._handle_failure_exception(e)
            return

        super()._handle_payload_build_error(e)

    def _set_safe_defaults(self) -> None:
        self.parameter_output_values["generation_id"] = ""
        self.parameter_output_values["provider_response"] = None
        self.parameter_output_values["video_url"] = None
