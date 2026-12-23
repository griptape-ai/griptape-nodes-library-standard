from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from typing import Any

from griptape.artifacts import AudioArtifact, ImageArtifact, ImageUrlArtifact
from griptape.artifacts.audio_url_artifact import AudioUrlArtifact
from griptape.artifacts.error_artifact import ErrorArtifact
from griptape.artifacts.url_artifact import UrlArtifact
from griptape.artifacts.video_url_artifact import VideoUrlArtifact
from griptape_nodes.exe_types.core_types import ParameterGroup, ParameterList, ParameterMode
from griptape_nodes.exe_types.param_components.model_access_component import ModelAccessComponent
from griptape_nodes.exe_types.param_components.project_file_parameter import ProjectFileParameter
from griptape_nodes.exe_types.param_types.parameter_bool import ParameterBool
from griptape_nodes.exe_types.param_types.parameter_dict import ParameterDict
from griptape_nodes.exe_types.param_types.parameter_image import ParameterImage
from griptape_nodes.exe_types.param_types.parameter_int import ParameterInt
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.exe_types.param_types.parameter_video import ParameterVideo
from griptape_nodes.traits.file_format import FileFormat, FileFormatKind
from griptape_nodes.traits.options import Options
from griptape_nodes.utils.artifact_normalization import normalize_artifact_input, normalize_artifact_list

from griptape_nodes_library.media import MediaKind, coerce_media_url_or_data_uri, prepare_media_data_uri
from griptape_nodes_library.media.public_urls import (
    PublicListItemUrl,
    adelete_uploaded_artifacts,
    gather_limited,
    public_list_item_helpers,
)
from griptape_nodes_library.proxy import ArtifactKind, GriptapeProxyNode
from griptape_nodes_library.utils.option_utils import restrict_option_choices

logger = logging.getLogger("griptape_nodes")

__all__ = ["HappyWanVideoGeneration"]

HAPPYWAN_MODEL_ID = "happywan"
HAPPYWAN_PRIME_MODEL_ID = "happywan-prime"
MODEL_OPTIONS = [HAPPYWAN_MODEL_ID, HAPPYWAN_PRIME_MODEL_ID]

# Per the HappyWan API reference, reference media is capped per kind. The caps sum to the
# API's combined 70-item limit, so they enforce it too.
MAX_REFERENCE_IMAGES = 50
MAX_REFERENCE_VIDEOS = 10
MAX_REFERENCE_AUDIO = 10

PROMPT_MAX_LENGTH = 25_000

RESOLUTION_CHOICES = ["480P", "720P", "1080P"]
PRIME_RESOLUTION_CHOICES = [*RESOLUTION_CHOICES, "4K"]
DEFAULT_RESOLUTION = "720P"
RESOLUTION_4K = "4K"

DYNAMIC_RANGE_CHOICES = ["sdr", "hdr"]
DEFAULT_DYNAMIC_RANGE = "sdr"
DYNAMIC_RANGE_HDR = "hdr"

ALL_RATIO_CHOICES = ("adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16")
# 4K-only ratio choices, per the HappyWan API reference.
RATIO_CHOICES_4K_ONLY = ("UHD", "DCI")
ADAPTIVE_ONLY_RATIO_CHOICES = ("adaptive",)
DEFAULT_RATIO = "adaptive"

MIN_DURATION = 2
MAX_DURATION = 45
SMART_DURATION = -1
ALL_DURATION_CHOICES = (SMART_DURATION, *range(MIN_DURATION, MAX_DURATION + 1))
SMART_ONLY_DURATION_CHOICES = (SMART_DURATION,)

OUTPUT_FORMAT_CHOICES = ["mp4", "mov"]
DEFAULT_OUTPUT_FORMAT = "mp4"
OUTPUT_FILENAME_BASE = "happywan_video"
LAST_FRAME_FILENAME = "happywan_last_frame.jpg"

REFERENCE_IMAGES_PARAMETER = "reference_images"
REFERENCE_VIDEOS_PARAMETER = "reference_videos"
REFERENCE_AUDIO_PARAMETER = "reference_audio"
REFERENCE_PARAMETERS = (REFERENCE_IMAGES_PARAMETER, REFERENCE_VIDEOS_PARAMETER, REFERENCE_AUDIO_PARAMETER)
# parameter name -> (media kind, the API's media type), in payload order.
REFERENCE_MEDIA: dict[str, tuple[MediaKind, str]] = {
    REFERENCE_IMAGES_PARAMETER: ("image", "reference_image"),
    REFERENCE_VIDEOS_PARAMETER: ("video", "reference_video"),
    REFERENCE_AUDIO_PARAMETER: ("audio", "reference_audio"),
}
FRAME_PARAMETERS = ("first_frame", "last_frame")

UPLOAD_DISCLAIMER = "The HappyWan service utilizes this URL to access the reference media."

STATUS_FAILED = "FAILED"
STATUS_CANCELED = "CANCELED"
STATUS_UNKNOWN = "UNKNOWN"


class ReferenceTaskType(StrEnum):
    """The ``reference_task_type`` values the HappyWan API accepts.

    ``auto`` infers the task from the media and is the only value the API permits for a text-only
    or first/last-frame request. ``reference`` needs at least one reference input; ``edit`` and
    ``extend`` take only reference videos and need at least one.
    """

    AUTO = "auto"
    REFERENCE = "reference"
    EDIT = "edit"
    EXTEND = "extend"


TASK_TYPE_OPTIONS = [task_type.value for task_type in ReferenceTaskType]
REFERENCE_VIDEO_REQUIRED_TASKS = (ReferenceTaskType.EDIT, ReferenceTaskType.EXTEND)


@dataclass(frozen=True)
class HappyWanModelCapabilities:
    """What one HappyWan model accepts.

    Args:
        display_name: The model's name in error messages and tooltips.
        resolutions: The ``resolution`` values the model accepts.
        supports_4k: Whether the model offers 4K (and its dependent dynamic_range/ratio options).
    """

    display_name: str
    resolutions: tuple[str, ...]
    supports_4k: bool


HAPPYWAN_MODEL_CAPABILITIES: dict[str, HappyWanModelCapabilities] = {
    HAPPYWAN_MODEL_ID: HappyWanModelCapabilities(
        display_name="HappyWan", resolutions=tuple(RESOLUTION_CHOICES), supports_4k=False
    ),
    HAPPYWAN_PRIME_MODEL_ID: HappyWanModelCapabilities(
        display_name="HappyWan Prime", resolutions=tuple(PRIME_RESOLUTION_CHOICES), supports_4k=True
    ),
}


def _get_model_capabilities(model_id: str) -> HappyWanModelCapabilities:
    """Return the capability record for a model id, defaulting to HappyWan.

    A model value can arrive over a connection, so an unrecognized value must not raise here --
    ``_validate_parameters`` reports it with an actionable message instead.
    """
    return HAPPYWAN_MODEL_CAPABILITIES.get(model_id, HAPPYWAN_MODEL_CAPABILITIES[HAPPYWAN_MODEL_ID])


def _model_display_name(model_id: str) -> str:
    """Return the model's display name, or the raw id for a model this node does not know."""
    capabilities = HAPPYWAN_MODEL_CAPABILITIES.get(model_id)
    return capabilities.display_name if capabilities else model_id


class HappyWanVideoGeneration(GriptapeProxyNode):
    """Generate a video using Alibaba's HappyWan or HappyWan Prime via the Griptape Cloud model proxy.

    HappyWan Prime adds 4K resolution (with an HDR option and two 4K-only aspect ratios); HappyWan
    is capped at 1080P.

    The ``task_type`` parameter is the API's ``reference_task_type``: ``auto`` infers the task from
    the inputs (text only, first/last frame, or references). ``reference`` needs at least one
    reference image, video, or audio input; ``edit`` and ``extend`` take only reference videos and
    need at least one. Frames can't be combined with references. ``edit`` also locks ``ratio`` to
    adaptive and ``duration`` to -1 (intelligent mode), and ``extend`` locks ``ratio`` to adaptive.

    Documentation: https://www.alibabacloud.com/help/en/model-studio/happywan-video-generation-api-reference

    Inputs:
        - model (str): HappyWan model to use (default: "happywan")
        - prompt (str): Text description (max 25,000 characters). Prompt and/or media required.
        - task_type (str): auto, reference, edit, or extend (default: auto)
        - first_frame / last_frame (ImageUrlArtifact): Optional frame images
        - reference_images (list): Up to 50 reference images
        - reference_videos (list): Up to 10 reference videos (45s combined)
        - reference_audio (list): Up to 10 reference audio clips (45s combined)
        - resolution (str): 480P, 720P, 1080P, or 4K (HappyWan Prime only)
        - dynamic_range (str): sdr or hdr; hdr only with 4K resolution
        - ratio (str): Output aspect ratio; locked to adaptive for edit/extend
        - duration (int): Video duration in seconds (2-45), or -1 for intelligent mode;
            locked to -1 for the edit task
        - audio (bool): Auto-generate audio for video (default: True)
        - return_last_frame (bool): Also return the generated video's last frame as a JPEG
        - output_format (str): mp4 or mov; mov is unavailable at 4K
        - watermark (bool): Add a watermark (default: False)

    Outputs:
        - generation_id (str): Griptape Cloud generation id
        - provider_response (dict): Verbatim response from the model proxy
        - video (VideoUrlArtifact): Generated video as URL artifact
        - last_frame_url (ImageUrlArtifact): Generated last frame, when return_last_frame is set
        - was_successful (bool): Whether the generation succeeded
        - result_details (str): Details about the generation result or any errors
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.category = "API Nodes"
        self.description = "Generate video via HappyWan through Griptape Cloud model proxy"

        model_param = ParameterString(
            name="model",
            default_value=HAPPYWAN_MODEL_ID,
            tooltip="Select the HappyWan model to use. HappyWan Prime additionally supports 4K resolution.",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            ui_options={"display_name": "Model"},
        )
        self.add_parameter(model_param)
        # License-policy dropdown: the component adds Options + refresh Button traits and
        # marks the models the license denies; the proxy base refuses a denied selection.
        self._model_access = ModelAccessComponent(
            node=self,
            parameter=model_param,
            model_choices=MODEL_OPTIONS,
            default_model=HAPPYWAN_MODEL_ID,
        )

        self.add_parameter(
            ParameterString(
                name="prompt",
                default_value="",
                tooltip=f"Text description (max {PROMPT_MAX_LENGTH:,} characters). Prompt and/or media is required.",
                multiline=True,
                placeholder_text="Describe the video...",
                allow_output=False,
                ui_options={"display_name": "Prompt"},
            )
        )

        self.add_parameter(
            ParameterString(
                name="task_type",
                default_value=ReferenceTaskType.AUTO.value,
                tooltip=(
                    "auto infers the task from the inputs: text only, first/last frame, or references. "
                    "reference requires at least one reference image, video, or audio input; edit and "
                    "extend take only reference videos and require at least one. Frames can't be "
                    "combined with references."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"display_name": "Task Type"},
                traits={Options(choices=list(TASK_TYPE_OPTIONS))},
            )
        )

        self.add_parameter(
            ParameterImage(
                name="first_frame",
                default_value=None,
                tooltip="Optional first frame image. Can't be combined with reference inputs.",
                allowed_modes={ParameterMode.INPUT},
                hide_property=True,
                ui_options={"display_name": "First Frame"},
            )
        )
        self.add_parameter(
            ParameterImage(
                name="last_frame",
                default_value=None,
                tooltip="Optional last frame image. Can't be combined with reference inputs.",
                allowed_modes={ParameterMode.INPUT},
                hide_property=True,
                ui_options={"display_name": "Last Frame"},
            )
        )

        self.add_parameter(
            ParameterList(
                name=REFERENCE_IMAGES_PARAMETER,
                item_converters=[
                    partial(normalize_artifact_input, artifact_type=ImageUrlArtifact, accepted_types=(ImageArtifact,))
                ],
                input_types=["ImageUrlArtifact", "ImageArtifact", "str"],
                default_value=[],
                tooltip=f"Optional reference images (up to {MAX_REFERENCE_IMAGES}).",
                allowed_modes={ParameterMode.INPUT},
                ui_options={"display_name": "Reference Images", "expander": True, "hide_property": True},
                child_prefix="Reference Image",
                max_items=MAX_REFERENCE_IMAGES,
            )
        )
        self.add_parameter(
            ParameterList(
                name=REFERENCE_VIDEOS_PARAMETER,
                input_types=["VideoUrlArtifact", "str"],
                type="VideoUrlArtifact",
                default_value=[],
                tooltip=(
                    f"Optional reference videos (up to {MAX_REFERENCE_VIDEOS}, 45s combined). Required for "
                    "the edit and extend task types -- the video being edited or extended."
                ),
                allowed_modes={ParameterMode.INPUT},
                ui_options={"display_name": "Reference Videos", "expander": True, "hide_property": True},
                child_prefix="Reference Video",
                max_items=MAX_REFERENCE_VIDEOS,
            )
        )
        self.add_parameter(
            ParameterList(
                name=REFERENCE_AUDIO_PARAMETER,
                item_converters=[
                    partial(normalize_artifact_input, artifact_type=AudioUrlArtifact, accepted_types=(AudioArtifact,))
                ],
                input_types=["AudioArtifact", "AudioUrlArtifact", "str"],
                default_value=[],
                tooltip=f"Optional reference audio (up to {MAX_REFERENCE_AUDIO} clips, 45s combined).",
                allowed_modes={ParameterMode.INPUT},
                ui_options={"display_name": "Reference Audio", "expander": True, "hide_property": True},
                child_prefix="Reference Audio",
                max_items=MAX_REFERENCE_AUDIO,
            )
        )
        for parameter_name in REFERENCE_PARAMETERS:
            reference_parameter = self.get_parameter_by_name(parameter_name)
            if reference_parameter is None:
                continue
            reference_parameter.set_badge(
                variant="cloud-upload",
                title="Media Upload",
                message=(
                    f"The {self.name} node requires public URLs for the parameter: {parameter_name}.\n\n"
                    f"{UPLOAD_DISCLAIMER}\n"
                    "Executing this node will generate short lived, public URLs for the media, which will be "
                    "cleaned up after execution.\n"
                ),
                hide_clear_button=False,
            )
        self._reference_helpers: list[PublicListItemUrl] = []

        with ParameterGroup(name="Generation Settings") as settings_group:
            ParameterString(
                name="resolution",
                default_value=DEFAULT_RESOLUTION,
                tooltip="Output resolution. 4K is available on HappyWan Prime only.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=list(RESOLUTION_CHOICES))},
            )

            ParameterString(
                name="dynamic_range",
                default_value=DEFAULT_DYNAMIC_RANGE,
                tooltip="Dynamic range. hdr is only available when resolution is 4K.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"display_name": "Dynamic Range"},
                traits={Options(choices=list(DYNAMIC_RANGE_CHOICES))},
            )

            ParameterString(
                name="ratio",
                default_value=DEFAULT_RATIO,
                tooltip=(
                    "Output aspect ratio. UHD and DCI are available at 4K resolution only, and not with a first "
                    "or last frame. Locked to "
                    "adaptive for the edit and extend task types, where the output keeps the input's "
                    "aspect ratio."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=list(ALL_RATIO_CHOICES))},
            )

            ParameterInt(
                name="duration",
                default_value=SMART_DURATION,
                tooltip=(
                    f"Video duration in seconds ({MIN_DURATION}-{MAX_DURATION}), or {SMART_DURATION} for "
                    f"intelligent mode. Locked to {SMART_DURATION} for the edit task type, where the output "
                    "duration is decided by the provider."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=list(ALL_DURATION_CHOICES))},
            )

            ParameterBool(
                name="audio",
                default_value=True,
                tooltip="Auto-generate audio for the video",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )

            ParameterBool(
                name="return_last_frame",
                default_value=False,
                tooltip="Also return the generated video's last frame as a JPEG.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )

            ParameterString(
                name="output_format",
                default_value=DEFAULT_OUTPUT_FORMAT,
                tooltip="Output container. mov is unavailable at 4K resolution.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=list(OUTPUT_FORMAT_CHOICES)), FileFormat(kind=FileFormatKind.VIDEO)},
            )

            ParameterBool(
                name="watermark",
                default_value=False,
                tooltip="Add a watermark to the video",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )

        self.add_node_element(settings_group)

        # OUTPUTS
        self.add_parameter(
            ParameterDict(
                name="provider_response",
                tooltip="Verbatim response from Griptape model proxy",
                allowed_modes={ParameterMode.OUTPUT},
                hide_property=True,
                hide=True,
            )
        )

        self.add_parameter(
            ParameterVideo(
                name="video",
                tooltip="Generated video as URL artifact",
                allowed_modes={ParameterMode.OUTPUT, ParameterMode.PROPERTY},
                settable=False,
                ui_options={"pulse_on_run": True},
            )
        )

        self.add_parameter(
            ParameterImage(
                name="last_frame_url",
                tooltip="Generated video's last frame, when Return Last Frame is enabled",
                allowed_modes={ParameterMode.OUTPUT},
                settable=False,
                hide=True,
                ui_options={"display_name": "Last Frame"},
            )
        )

        self._output_file = ProjectFileParameter(
            node=self,
            name="output_file",
            default_filename=self._default_output_filename(DEFAULT_OUTPUT_FORMAT),
        )
        self._output_file.add_parameter()

        self._last_frame_file = ProjectFileParameter(
            node=self,
            name="last_frame_file",
            default_filename=LAST_FRAME_FILENAME,
            ui_options={"hide": True},
        )
        self._last_frame_file.add_parameter()

        self._create_status_parameters(
            result_details_tooltip="Details about the video generation result or any errors",
            result_details_placeholder="Generation status and details will appear here.",
            parameter_group_initially_collapsed=True,
        )

        self._update_parameter_visibility()

    @staticmethod
    def _default_output_filename(output_format: str) -> str:
        return f"{OUTPUT_FILENAME_BASE}.{output_format}"

    def _sync_output_filename(self, output_format: str) -> None:
        """Rewrite the output filename's extension to match the chosen container.

        Only rewrites while the filename is still one of the format-derived defaults, so a
        filename the user typed is never clobbered.
        """
        current_value = self.get_parameter_value("output_file")
        default_filenames = {self._default_output_filename(fmt) for fmt in OUTPUT_FORMAT_CHOICES}
        if current_value not in default_filenames:
            return

        updated_value = self._default_output_filename(output_format)
        if current_value == updated_value:
            return

        self.set_parameter_value("output_file", updated_value)
        self.publish_update_to_parameter("output_file", updated_value)

    def _update_parameter_visibility(self) -> None:
        """Show the inputs the selected model and task type use, and lock the settings they constrain."""
        capabilities = _get_model_capabilities(self._get_api_model_id())
        restrict_option_choices(self, "resolution", list(capabilities.resolutions), fallback=DEFAULT_RESOLUTION)

        resolution = self.get_parameter_value("resolution") or DEFAULT_RESOLUTION
        is_4k = resolution == RESOLUTION_4K

        if is_4k:
            self.show_parameter_by_name(["dynamic_range"])
        else:
            self.hide_parameter_by_name(["dynamic_range"])
            if self.get_parameter_value("dynamic_range") != DEFAULT_DYNAMIC_RANGE:
                self.set_parameter_value("dynamic_range", DEFAULT_DYNAMIC_RANGE)

        if is_4k:
            restrict_option_choices(self, "output_format", [DEFAULT_OUTPUT_FORMAT], fallback=DEFAULT_OUTPUT_FORMAT)
        else:
            restrict_option_choices(self, "output_format", list(OUTPUT_FORMAT_CHOICES), fallback=DEFAULT_OUTPUT_FORMAT)

        task_type = self.get_parameter_value("task_type") or ReferenceTaskType.AUTO
        locks_adaptive_ratio = task_type in REFERENCE_VIDEO_REQUIRED_TASKS
        if locks_adaptive_ratio:
            restrict_option_choices(self, "ratio", list(ADAPTIVE_ONLY_RATIO_CHOICES), fallback=DEFAULT_RATIO)
        else:
            ratio_choices = [*ALL_RATIO_CHOICES, *RATIO_CHOICES_4K_ONLY] if is_4k else list(ALL_RATIO_CHOICES)
            restrict_option_choices(self, "ratio", ratio_choices, fallback=DEFAULT_RATIO)

        if task_type == ReferenceTaskType.EDIT:
            restrict_option_choices(self, "duration", list(SMART_ONLY_DURATION_CHOICES), fallback=SMART_DURATION)
        else:
            restrict_option_choices(self, "duration", list(ALL_DURATION_CHOICES), fallback=SMART_DURATION)

        if self.get_parameter_value("return_last_frame"):
            self.show_parameter_by_name(["last_frame_url", "last_frame_file"])
        else:
            self.hide_parameter_by_name(["last_frame_url", "last_frame_file"])

    def after_value_set(self, parameter: Any, value: Any) -> None:
        if parameter.name in FRAME_PARAMETERS:
            artifact = normalize_artifact_input(value, ImageUrlArtifact, accepted_types=(ImageArtifact,))
            if artifact != value:
                self.set_parameter_value(parameter.name, artifact)

        if parameter.name in {"model", "resolution", "task_type", "return_last_frame"}:
            self._update_parameter_visibility()

        if parameter.name == "output_format" and isinstance(value, str):
            self._sync_output_filename(value)

        return super().after_value_set(parameter, value)

    def validate_before_node_run(self) -> list[Exception] | None:
        exceptions = super().validate_before_node_run() or []
        try:
            self._validate_parameters(self._get_parameters())
        except ValueError as e:
            exceptions.append(e)
        return exceptions if exceptions else None

    def _get_parameters(self) -> dict[str, Any]:
        first_frame = normalize_artifact_input(
            self.get_parameter_value("first_frame"), ImageUrlArtifact, accepted_types=(ImageArtifact,)
        )
        last_frame = normalize_artifact_input(
            self.get_parameter_value("last_frame"), ImageUrlArtifact, accepted_types=(ImageArtifact,)
        )

        reference_images = self.get_parameter_value(REFERENCE_IMAGES_PARAMETER) or []
        normalized_reference_images = (
            normalize_artifact_list(reference_images, ImageUrlArtifact, accepted_types=(ImageArtifact,))
            if reference_images
            else []
        )
        reference_audio = self.get_parameter_value(REFERENCE_AUDIO_PARAMETER) or []
        normalized_reference_audio = (
            normalize_artifact_list(reference_audio, AudioUrlArtifact, accepted_types=(AudioArtifact,))
            if reference_audio
            else []
        )

        return {
            "model_id": self._get_api_model_id(),
            "prompt": self.get_parameter_value("prompt") or "",
            "task_type": self.get_parameter_value("task_type") or ReferenceTaskType.AUTO,
            "resolution": self.get_parameter_value("resolution") or DEFAULT_RESOLUTION,
            "dynamic_range": self.get_parameter_value("dynamic_range") or DEFAULT_DYNAMIC_RANGE,
            "ratio": self.get_parameter_value("ratio") or DEFAULT_RATIO,
            "duration": self.get_parameter_value("duration"),
            "audio": self.get_parameter_value("audio"),
            "return_last_frame": self.get_parameter_value("return_last_frame"),
            "output_format": self.get_parameter_value("output_format") or DEFAULT_OUTPUT_FORMAT,
            "watermark": self.get_parameter_value("watermark"),
            "first_frame": first_frame,
            "last_frame": last_frame,
            REFERENCE_IMAGES_PARAMETER: [value for value in normalized_reference_images if value],
            REFERENCE_VIDEOS_PARAMETER: [
                value for value in self.get_parameter_value(REFERENCE_VIDEOS_PARAMETER) or [] if value
            ],
            REFERENCE_AUDIO_PARAMETER: [value for value in normalized_reference_audio if value],
        }

    def _validate_parameters(self, params: dict[str, Any]) -> None:
        """Validate the model, media counts, task-type media requirements, and settings constraints."""
        model_id = params["model_id"]
        if model_id not in HAPPYWAN_MODEL_CAPABILITIES:
            supported = ", ".join(HAPPYWAN_MODEL_CAPABILITIES)
            msg = f"Unknown model {model_id!r}. Supported models: {supported}."
            raise ValueError(msg)
        capabilities = HAPPYWAN_MODEL_CAPABILITIES[model_id]

        prompt = params["prompt"]
        if len(prompt) > PROMPT_MAX_LENGTH:
            msg = f"'Prompt' is {len(prompt):,} characters, which is over the {PROMPT_MAX_LENGTH:,} character limit."
            raise ValueError(msg)

        has_frames = any(params.get(name) is not None for name in FRAME_PARAMETERS)
        has_references = any(params.get(name) for name in REFERENCE_PARAMETERS)

        self._validate_reference_counts(params)

        task_type = params["task_type"]
        if task_type not in TASK_TYPE_OPTIONS:
            supported = ", ".join(TASK_TYPE_OPTIONS)
            msg = f"Unknown task type {task_type!r}. Supported task types: {supported}."
            raise ValueError(msg)

        if has_frames and has_references:
            msg = (
                "'First Frame'/'Last Frame' can't be combined with reference images, videos, or audio. "
                "Clear the frame inputs or the reference inputs."
            )
            raise ValueError(msg)

        if task_type != ReferenceTaskType.AUTO:
            if has_frames:
                msg = (
                    f"'First Frame'/'Last Frame' inputs are only used when 'Task Type' is "
                    f"{ReferenceTaskType.AUTO}. Switch 'Task Type' to {ReferenceTaskType.AUTO}, or clear the "
                    "frame inputs."
                )
                raise ValueError(msg)
            if task_type in REFERENCE_VIDEO_REQUIRED_TASKS and not params.get(REFERENCE_VIDEOS_PARAMETER):
                msg = (
                    f"The {task_type} task type requires at least one reference video -- the video to "
                    f"{task_type}. Connect a video to 'Reference Videos', or switch 'Task Type'."
                )
                raise ValueError(msg)
            if not has_references:
                msg = (
                    f"The {task_type} task type requires at least one reference image, video, or audio "
                    f"input. Connect a reference, or switch 'Task Type' to {ReferenceTaskType.AUTO}."
                )
                raise ValueError(msg)
            if task_type in REFERENCE_VIDEO_REQUIRED_TASKS and (
                params.get(REFERENCE_IMAGES_PARAMETER) or params.get(REFERENCE_AUDIO_PARAMETER)
            ):
                msg = (
                    f"The {task_type} task type only takes reference videos. Clear 'Reference Images' and "
                    f"'Reference Audio', or switch 'Task Type' to {ReferenceTaskType.REFERENCE}."
                )
                raise ValueError(msg)

        if not prompt.strip() and not has_frames and not has_references:
            msg = "Provide a 'Prompt' and/or at least one media input (frame or reference)."
            raise ValueError(msg)

        resolution = params["resolution"]
        if resolution not in capabilities.resolutions:
            accepted = ", ".join(capabilities.resolutions)
            msg = f"{_model_display_name(model_id)} supports resolution {accepted}, got {resolution!r}."
            raise ValueError(msg)
        is_4k = resolution == RESOLUTION_4K

        dynamic_range = params["dynamic_range"]
        if dynamic_range not in DYNAMIC_RANGE_CHOICES:
            accepted = ", ".join(DYNAMIC_RANGE_CHOICES)
            msg = f"'Dynamic Range' must be one of {accepted}, got {dynamic_range!r}."
            raise ValueError(msg)
        if dynamic_range == DYNAMIC_RANGE_HDR and not is_4k:
            msg = "'Dynamic Range' can only be hdr when 'Resolution' is 4K."
            raise ValueError(msg)

        if is_4k and params["output_format"] != DEFAULT_OUTPUT_FORMAT:
            msg = f"'Output Format' must be {DEFAULT_OUTPUT_FORMAT} when 'Resolution' is 4K."
            raise ValueError(msg)

        self._validate_ratio_and_duration(params, task_type=task_type, is_4k=is_4k)

    def _validate_reference_counts(self, params: dict[str, Any]) -> None:
        """Raise if any reference list exceeds the API's per-kind limit."""
        caps = {
            REFERENCE_IMAGES_PARAMETER: (MAX_REFERENCE_IMAGES, "reference images"),
            REFERENCE_VIDEOS_PARAMETER: (MAX_REFERENCE_VIDEOS, "reference videos"),
            REFERENCE_AUDIO_PARAMETER: (MAX_REFERENCE_AUDIO, "reference audio clips"),
        }
        for parameter_name, (cap, label) in caps.items():
            count = len(params.get(parameter_name) or [])
            if count > cap:
                msg = f"HappyWan supports up to {cap} {label}, got {count}."
                raise ValueError(msg)

    def _validate_ratio_and_duration(self, params: dict[str, Any], *, task_type: str, is_4k: bool) -> None:
        """Raise if ratio or duration is outside what the provider accepts for this task type.

        The dropdowns are already narrowed, but either value can arrive over a connection.
        """
        ratio = params["ratio"]
        if task_type in REFERENCE_VIDEO_REQUIRED_TASKS:
            if ratio != DEFAULT_RATIO:
                msg = (
                    f"The {task_type} task type only supports ratio {DEFAULT_RATIO}, got {ratio!r}. The "
                    "output keeps the aspect ratio of its input."
                )
                raise ValueError(msg)
        else:
            accepted_ratios = [*ALL_RATIO_CHOICES, *RATIO_CHOICES_4K_ONLY] if is_4k else ALL_RATIO_CHOICES
            if ratio not in accepted_ratios:
                accepted = ", ".join(accepted_ratios)
                msg = f"'Ratio' must be one of {accepted}, got {ratio!r}."
                raise ValueError(msg)
            has_frames = any(params.get(name) is not None for name in FRAME_PARAMETERS)
            if ratio in RATIO_CHOICES_4K_ONLY and has_frames:
                msg = (
                    f"'Ratio' {ratio} can't be used with 'First Frame'/'Last Frame': HappyWan doesn't support "
                    "it for image to video. Choose another ratio, or clear the frame inputs."
                )
                raise ValueError(msg)

        duration = params.get("duration")
        if duration is None:
            return
        if task_type == ReferenceTaskType.EDIT:
            if duration != SMART_DURATION:
                msg = (
                    f"The {ReferenceTaskType.EDIT} task type only supports duration {SMART_DURATION}, got "
                    f"{duration}. The output duration is decided by the provider."
                )
                raise ValueError(msg)
        elif duration not in ALL_DURATION_CHOICES:
            msg = (
                f"'Duration' must be between {MIN_DURATION}-{MAX_DURATION} seconds or {SMART_DURATION} for "
                f"intelligent mode, got {duration}."
            )
            raise ValueError(msg)

    async def aprocess(self) -> None:
        try:
            await super().aprocess()
        finally:
            helpers = self._reference_helpers
            self._reference_helpers = []
            await adelete_uploaded_artifacts(helpers, node_name=self.name)

    async def _build_payload(self) -> dict[str, Any]:
        """Build the request payload for the HappyWan API."""
        params = self._get_parameters()
        self._validate_parameters(params)

        media: list[dict[str, str]] = []
        await self._append_frame(media, params["first_frame"], media_type="first_frame", label="'First Frame'")
        await self._append_frame(media, params["last_frame"], media_type="last_frame", label="'Last Frame'")
        media += await self._upload_reference_media(params)

        input_dict: dict[str, Any] = {}
        if params["prompt"].strip():
            input_dict["prompt"] = params["prompt"]
        if media:
            input_dict["media"] = media

        parameters: dict[str, Any] = {
            "reference_task_type": params["task_type"],
            "resolution": params["resolution"],
            "ratio": params["ratio"],
            "duration": int(params["duration"]),
            "audio": bool(params["audio"]),
            "return_last_frame": bool(params["return_last_frame"]),
            "output_format": params["output_format"],
            "watermark": bool(params["watermark"]),
        }
        if params["resolution"] == RESOLUTION_4K:
            parameters["dynamic_range"] = params["dynamic_range"]

        return {
            "model": params["model_id"],
            "input": input_dict,
            "parameters": parameters,
        }

    async def _append_frame(self, media: list[dict[str, str]], value: Any, *, media_type: str, label: str) -> None:
        if not value:
            return
        url = await prepare_media_data_uri(value, kind="image", node_name=self.name)
        if not url:
            msg = f"{label} could not be loaded. Check that the file exists and is a supported image."
            raise ValueError(msg)
        media.append({"type": media_type, "url": url})

    async def _upload_reference_media(self, params: dict[str, Any]) -> list[dict[str, str]]:
        """Return the payload entries for every reference input, each as a public URL.

        The API takes reference videos only as URLs. Images and audio go the same way because inlined
        as base64 they pass Griptape Cloud's 100 MB request limit well before the API's own item limits.
        """
        media_types: list[str] = []
        helpers: list[PublicListItemUrl] = []
        for parameter_name, (kind, media_type) in REFERENCE_MEDIA.items():
            values = [self._publishable_value(value, kind=kind) for value in params[parameter_name]]
            helpers += public_list_item_helpers(self, values, name=parameter_name, disclaimer_message=UPLOAD_DISCLAIMER)
            media_types += [media_type] * len(values)

        # Kept on the node so aprocess deletes these uploads, including after a failed run.
        self._reference_helpers = helpers
        urls = await gather_limited([helper.aget_public_url_for_parameter() for helper in helpers])
        return [{"type": media_type, "url": url} for media_type, url in zip(media_types, urls, strict=True)]

    @staticmethod
    def _publishable_value(value: Any, *, kind: MediaKind) -> Any:
        """The value in a form the upload helper reads: it takes URL artifacts and strings, not raw media."""
        if isinstance(value, UrlArtifact | ErrorArtifact):
            return value
        location = coerce_media_url_or_data_uri(value, kind=kind)
        if not location:
            msg = f"A reference {kind} could not be read. Check that every reference {kind} input is a supported file."
            raise ValueError(msg)
        return location

    async def _parse_result(self, result_json: dict[str, Any], generation_id: str) -> None:
        status = self._extract_status(result_json) or STATUS_UNKNOWN
        if status in {STATUS_FAILED, STATUS_CANCELED}:
            self.parameter_output_values["video"] = None
            error_details = self._provider_failure_message(
                self._extract_error_message(result_json),
                f"The generation ended as {status} and the provider gave no reason.",
            )
            self._set_status_results(was_successful=False, result_details=error_details)
            return

        if not await self._save_generated_media(
            generation_id,
            "video",
            lambda v, n: VideoUrlArtifact(value=v, name=n),
            kind=ArtifactKind.VIDEO,
        ):
            return

        if self.get_parameter_value("return_last_frame"):
            video = self.parameter_output_values["video"]
            last_frame_note = await self._save_last_frame(generation_id)
            self._set_status_results(
                was_successful=True,
                result_details=f"Video generated successfully and saved as {video.name}. {last_frame_note}",
            )

    async def _save_last_frame(self, generation_id: str) -> str:
        """Save the hosted last frame and return a sentence describing the outcome.

        The video has already been saved at this point, so a missing or unretrievable last frame
        leaves ``last_frame_url`` unset rather than failing the whole node.
        """
        try:
            artifact = await self._hosted_artifact(generation_id, kind=ArtifactKind.IMAGE)
            saved = await self._save_artifact_to_project(artifact, generation_id, output_file=self._last_frame_file)
        except Exception as e:
            logger.warning("%s could not retrieve the last frame: %s", self.name, e)
            self.parameter_output_values["last_frame_url"] = None
            return f"The last frame could not be retrieved: {e}"

        self.parameter_output_values["last_frame_url"] = ImageUrlArtifact(value=saved.location, name=saved.name)
        return f"Last frame saved as {saved.name}."

    def _extract_error_message(self, response_json: dict[str, Any] | None) -> str:
        """Extract the provider's reason from a failed generation response."""
        if not response_json:
            return ""
        error = response_json.get("error")
        if isinstance(error, dict):
            reason = str(error.get("message") or error.get("error") or "")
            if reason:
                return reason
        elif error:
            return str(error)
        return super()._extract_error_message(response_json)

    def _set_safe_defaults(self) -> None:
        """Set safe default values for outputs."""
        self.parameter_output_values["generation_id"] = ""
        self.parameter_output_values["provider_response"] = None
        self.parameter_output_values["video"] = None
        self.parameter_output_values["last_frame_url"] = None

    @staticmethod
    def _extract_status(response_json: dict[str, Any] | None) -> str | None:
        """Extract task status from response."""
        if not response_json:
            return None
        task_status = response_json.get("task_status")
        if isinstance(task_status, str):
            return task_status
        return None
