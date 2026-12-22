from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from typing import Any, ClassVar

from griptape.artifacts import AudioArtifact, ImageArtifact, ImageUrlArtifact
from griptape.artifacts.audio_url_artifact import AudioUrlArtifact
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

from griptape_nodes_library.assets import (
    ASSET_KIND_AUDIO,
    ASSET_KIND_IMAGE,
    ASSET_KIND_VIDEO,
    ASSET_REFERENCE_TYPE_NAMES,
    get_provider_asset_kind,
    is_provider_asset_reference,
)
from griptape_nodes_library.proxy import ArtifactKind, griptape_proxy_node
from griptape_nodes_library.video.seedance_common import (
    AUTO_REGISTER_PARAMETER,
    AUTO_REGISTER_TOOLTIP,
    SeedanceProxyNode,
    coerce_video_url,
    next_reference_number,
)

logger = logging.getLogger("griptape_nodes")

__all__ = ["Seedance25VideoGeneration"]

SEEDANCE_2_5_MODEL_ID = "dreamina-seedance-2-5-260628"
SEEDANCE_2_5_FLASH_MODEL_ID = "dreamina-seedance-2-5-flash-261115"
SEEDANCE_2_6_MODEL_ID = "dreamina-seedance-2-6-261215"

# Reference asset limits per model, per the BytePlus docs. Each kind has its own cap and the combined
# count across all three kinds is capped separately. The list inputs are sized to the Seedance 2.5
# caps; Flash has lower caps and is held to them at validation.
MAX_REFERENCE_IMAGES = 30
MAX_REFERENCE_VIDEOS = 10
MAX_REFERENCE_AUDIO = 10
MAX_TOTAL_REFERENCE_ASSETS = 50

FLASH_MAX_REFERENCE_IMAGES = 10
FLASH_MAX_REFERENCE_VIDEOS = 5
FLASH_MAX_REFERENCE_AUDIO = 5
# BytePlus documents only the per-kind Flash caps and states no separate combined total, so this is
# their sum. If BytePlus publishes a different total, change it here and the sum test will flag it.
FLASH_MAX_TOTAL_REFERENCE_ASSETS = 20
FLASH_RESOLUTION_CHOICES = ("480p", "720p")

# Seedance 2.6 drops 480p (no Draft mode to render it for) but is otherwise full-sized: same
# reference caps as Seedance 2.5.
SEEDANCE_2_6_RESOLUTION_CHOICES = ("720p", "1080p", "4k")

MIN_DURATION = 4
MAX_DURATION = 30
SMART_DURATION = -1

RESOLUTION_CHOICES = ["480p", "720p", "1080p", "4k"]
DEFAULT_RESOLUTION = "720p"
# The provider accepts only 480p for a Draft and only 1080p or 4K for its Final.
DRAFT_RESOLUTION = "480p"
FINAL_RESOLUTION_CHOICES = ["1080p", "4k"]
DEFAULT_FINAL_RESOLUTION = "1080p"
HEVC_TOOLTIP_NOTE = (
    "1080p and 4k output use 10-bit color depth and H.265/HEVC encoding, which some players cannot "
    "open — try VLC or mpv if the video will not play."
)
OUTPUT_FORMAT_CHOICES = ["mp4", "mov"]
DEFAULT_OUTPUT_FORMAT = "mp4"
OUTPUT_FILENAME_BASE = "seedance_2_5_video"
LAST_FRAME_FILENAME = "seedance_2_5_last_frame.png"

ALL_RATIO_CHOICES = ("adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16")
ADAPTIVE_ONLY_RATIO_CHOICES = ("adaptive",)
ALL_DURATION_CHOICES = (SMART_DURATION, *range(MIN_DURATION, MAX_DURATION + 1))
SMART_ONLY_DURATION_CHOICES = (SMART_DURATION,)

REFERENCE_IMAGES_PARAMETER = "reference_images"
REFERENCE_VIDEOS_PARAMETER = "reference_videos"
REFERENCE_AUDIO_PARAMETER = "reference_audio"
REFERENCE_PARAMETERS = (REFERENCE_IMAGES_PARAMETER, REFERENCE_VIDEOS_PARAMETER, REFERENCE_AUDIO_PARAMETER)
FRAME_PARAMETERS = ("first_frame", "last_frame")

# Seedance 2.5 registers private assets through the Griptape Cloud proxy, the same as the 2.0 models.
SUPPORTS_PRIVATE_ASSETS = True


class GenerationMode(StrEnum):
    NORMAL = "Normal"
    DRAFT = "Draft"
    FINAL = "Final"


@dataclass(frozen=True)
class SeedanceModelCapabilities:
    """What one Seedance 2.5 series model accepts, per the BytePlus model docs.

    Args:
        display_name: The model's name in error messages and tooltips.
        resolutions: The ``resolution`` values the model accepts in Normal mode.
        max_reference_images: Cap on the reference image list.
        max_reference_videos: Cap on the reference video list.
        max_reference_audio: Cap on the reference audio list.
        max_total_references: Cap on the combined count across all three reference kinds.
        supports_draft: Whether the model offers the Draft and Final modes.
    """

    display_name: str
    resolutions: tuple[str, ...]
    max_reference_images: int
    max_reference_videos: int
    max_reference_audio: int
    max_total_references: int
    supports_draft: bool


# Single source of truth for per-model capabilities, keyed by provider model id. Adding a model is
# one row here. Task types, ratios, durations, and audio generation are shared across the series.
SEEDANCE_MODEL_CAPABILITIES: dict[str, SeedanceModelCapabilities] = {
    SEEDANCE_2_5_MODEL_ID: SeedanceModelCapabilities(
        display_name="Seedance 2.5",
        resolutions=tuple(RESOLUTION_CHOICES),
        max_reference_images=MAX_REFERENCE_IMAGES,
        max_reference_videos=MAX_REFERENCE_VIDEOS,
        max_reference_audio=MAX_REFERENCE_AUDIO,
        max_total_references=MAX_TOTAL_REFERENCE_ASSETS,
        supports_draft=True,
    ),
    SEEDANCE_2_5_FLASH_MODEL_ID: SeedanceModelCapabilities(
        display_name="Seedance 2.5 Flash",
        resolutions=FLASH_RESOLUTION_CHOICES,
        max_reference_images=FLASH_MAX_REFERENCE_IMAGES,
        max_reference_videos=FLASH_MAX_REFERENCE_VIDEOS,
        max_reference_audio=FLASH_MAX_REFERENCE_AUDIO,
        max_total_references=FLASH_MAX_TOTAL_REFERENCE_ASSETS,
        supports_draft=False,
    ),
    SEEDANCE_2_6_MODEL_ID: SeedanceModelCapabilities(
        display_name="Seedance 2.6",
        resolutions=SEEDANCE_2_6_RESOLUTION_CHOICES,
        max_reference_images=MAX_REFERENCE_IMAGES,
        max_reference_videos=MAX_REFERENCE_VIDEOS,
        max_reference_audio=MAX_REFERENCE_AUDIO,
        max_total_references=MAX_TOTAL_REFERENCE_ASSETS,
        supports_draft=False,
    ),
}
FLASH_CAPABILITIES = SEEDANCE_MODEL_CAPABILITIES[SEEDANCE_2_5_FLASH_MODEL_ID]
SEEDANCE_2_6_CAPABILITIES = SEEDANCE_MODEL_CAPABILITIES[SEEDANCE_2_6_MODEL_ID]


def _get_model_capabilities(model_id: str) -> SeedanceModelCapabilities:
    """Return the capability record for a model id, defaulting to Seedance 2.5.

    A model value can arrive over a connection, so an unrecognized value must not raise here —
    ``_validate_parameters`` reports it with an actionable message instead.
    """
    return SEEDANCE_MODEL_CAPABILITIES.get(model_id, SEEDANCE_MODEL_CAPABILITIES[SEEDANCE_2_5_MODEL_ID])


def _model_display_name(model_id: str) -> str:
    """Return the model's display name, or the raw id for a model this node does not know."""
    capabilities = SEEDANCE_MODEL_CAPABILITIES.get(model_id)
    return capabilities.display_name if capabilities else model_id


def _join_choices(choices: tuple[str, ...]) -> str:
    """Join choices for a tooltip: ``480p and 720p``, ``a, b and c``."""
    if len(choices) < 2:  # noqa: PLR2004
        return "".join(choices)
    return f"{', '.join(choices[:-1])} and {choices[-1]}"


class SeedanceTask(StrEnum):
    """The five task types Seedance 2.5 classifies a request into.

    The provider infers the task from ``content.role`` plus the prompt's intent, and applies
    per-task constraints to ``ratio`` and ``duration``. This node makes the task an explicit
    choice, validates its constraints before submitting, and declares the three reference
    subtasks to the provider through ``omni_reference_task_type``.
    """

    TEXT_TO_VIDEO = "Text to Video"
    FIRST_LAST_FRAME = "First/Last Frame"
    REFERENCE_TO_VIDEO = "Reference to Video"
    VIDEO_EDITING = "Video Editing"
    VIDEO_EXTENSION = "Video Extension"


class OmniReferenceTaskType(StrEnum):
    """The ``omni_reference_task_type`` values Seedance 2.5 accepts for omni reference tasks.

    Declaring the subtask makes the provider validate that subtask's ratio/duration constraints
    synchronously, when the task is submitted, instead of asynchronously after it has queued. The
    provider's ``auto`` default is deliberately absent: omitting the field is equivalent to it,
    and the node always knows which task the user selected.
    """

    REFERENCE = "reference"
    EDIT = "edit"
    EXTEND = "extend"


@dataclass(frozen=True)
class TaskConstraints:
    """The provider constraints that apply to one Seedance 2.5 task type.

    Args:
        allows_frames: Whether first_frame/last_frame inputs belong to this task.
        allows_references: Whether the reference image/video/audio lists belong to this task.
        requires_reference_video: Whether at least one reference video is mandatory.
        ratio_choices: The ``ratio`` values the provider accepts for this task.
        duration_choices: The ``duration`` values the provider accepts for this task.
        trigger_keywords: Words the prompt must contain for the provider to classify the request
            as this task. Empty when the task needs no prompt trigger.
        omni_reference_task_type: The subtask name to declare to the provider for this task, or
            None for the tasks that are not omni reference tasks.
    """

    allows_frames: bool
    allows_references: bool
    requires_reference_video: bool
    ratio_choices: tuple[str, ...]
    duration_choices: tuple[int, ...]
    trigger_keywords: tuple[str, ...]
    omni_reference_task_type: str | None


# Single source of truth for the per-task constraints, straight from the Seedance 2.5
# task-specific constraints table. Adding a task type is one row here.
TASK_CONSTRAINTS: dict[SeedanceTask, TaskConstraints] = {
    SeedanceTask.TEXT_TO_VIDEO: TaskConstraints(
        allows_frames=False,
        allows_references=False,
        requires_reference_video=False,
        ratio_choices=ALL_RATIO_CHOICES,
        duration_choices=ALL_DURATION_CHOICES,
        trigger_keywords=(),
        omni_reference_task_type=None,
    ),
    SeedanceTask.FIRST_LAST_FRAME: TaskConstraints(
        allows_frames=True,
        allows_references=False,
        requires_reference_video=False,
        # The output keeps the first frame's aspect ratio, so no ratio can be specified.
        ratio_choices=ADAPTIVE_ONLY_RATIO_CHOICES,
        duration_choices=ALL_DURATION_CHOICES,
        trigger_keywords=(),
        # Its own task type, declared through content.role rather than a reference subtask.
        omni_reference_task_type=None,
    ),
    SeedanceTask.REFERENCE_TO_VIDEO: TaskConstraints(
        allows_frames=False,
        allows_references=True,
        requires_reference_video=False,
        ratio_choices=ALL_RATIO_CHOICES,
        duration_choices=ALL_DURATION_CHOICES,
        trigger_keywords=(),
        omni_reference_task_type=OmniReferenceTaskType.REFERENCE,
    ),
    SeedanceTask.VIDEO_EDITING: TaskConstraints(
        allows_frames=False,
        allows_references=True,
        requires_reference_video=True,
        # The output keeps the edited video's aspect ratio and duration.
        ratio_choices=ADAPTIVE_ONLY_RATIO_CHOICES,
        duration_choices=SMART_ONLY_DURATION_CHOICES,
        trigger_keywords=("edit", "add", "delete", "remove", "modify", "replace", "change"),
        omni_reference_task_type=OmniReferenceTaskType.EDIT,
    ),
    SeedanceTask.VIDEO_EXTENSION: TaskConstraints(
        allows_frames=False,
        allows_references=True,
        requires_reference_video=True,
        # The output keeps the extended video's aspect ratio.
        ratio_choices=ADAPTIVE_ONLY_RATIO_CHOICES,
        duration_choices=ALL_DURATION_CHOICES,
        trigger_keywords=("extend", "continue"),
        omni_reference_task_type=OmniReferenceTaskType.EXTEND,
    ),
}

PROMPT_TIPS_MESSAGE = (
    "Reference assets are addressed positionally in the prompt: @Image 1, @Video 1, @Audio 1 "
    "follow the order of the reference lists below.\n\n"
    "Audio cues use special characters: () for music, <> for sound effects, {} for dialogue, "
    "and 【】 for subtitles.\n\n"
    "The provider checks the prompt against the selected task, so for Video Editing and Video "
    "Extension the prompt must name what you want done — e.g. 'Remove everyone in @Video 1 "
    "except the protagonist' or 'Extend @Video 1 backward'."
)

REFERENCE_VIDEO_UPLOAD_MESSAGE = (
    "This node requires a public URL for each reference video.\n\n"
    "Seedance does not accept video base64, so each reference video is uploaded to Griptape Cloud "
    "static storage to obtain a temporary public URL, which the Seedance service then fetches. "
    "The upload is deleted when the run finishes, unless the run is a Draft that did not fail: "
    "its Final can fetch the Draft's references again, so they stay in your Griptape Cloud bucket."
)


def _get_task_constraints(task: str) -> TaskConstraints:
    """Return the constraint record for a task value, defaulting to the least restrictive task.

    A task value can arrive over a connection, so an unrecognized value must not raise here —
    ``_validate_parameters`` reports it with an actionable message instead.
    """
    for member in SeedanceTask:
        if task == member:
            return TASK_CONSTRAINTS[member]
    return TASK_CONSTRAINTS[SeedanceTask.TEXT_TO_VIDEO]


# Named and filed for Seedance 2.5, the first model this node offered, but it now serves the whole
# Seedance line (2.5, 2.5 Flash, 2.6). The class name and file path stay as they are because saved
# workflows reference them directly; add new models as rows in SEEDANCE_MODEL_CAPABILITIES rather
# than renaming or splitting this class.
class Seedance25VideoGeneration(SeedanceProxyNode):
    """Generate a video using Dreamina Seedance 2.5, 2.5 Flash, or 2.6 via the Griptape Cloud model proxy.

    Seedance 2.6 is the default model: it has no Draft or Final mode and drops 480p, but otherwise
    matches Seedance 2.5's resolutions, task types, and reference limits. Flash is the faster,
    cheaper model. It supports 480p and 720p only, takes fewer references (10 images, 5 videos, 5
    audio clips), and has no Draft or Final mode either.

    Seedance 2.5 classifies each request into one of five task types from the media roles and the
    prompt's intent, and locks `ratio`/`duration` per task. The `task` parameter makes that choice
    explicit so the node can show the right inputs, narrow the settings to the values the provider
    accepts, and reject a mismatched request before it is queued. For the three reference subtasks
    the node also declares the task via `omni_reference_task_type`, which moves the provider's own
    constraint checks to submission time; a prompt that contradicts the declared task is still
    only reported asynchronously, after the task starts processing.

    Tasks:
    - Text to Video: prompt only
    - First/Last Frame: first and/or last frame images (ratio locked to adaptive)
    - Reference to Video: up to 30 images + 10 videos + 10 audio clips as references
    - Video Editing: edit a reference video (ratio locked to adaptive, duration locked to -1)
    - Video Extension: extend a reference video (ratio locked to adaptive)

    Inputs:
        - model_id (str): Seedance 2.5, Seedance 2.5 Flash, or Seedance 2.6 (default: Seedance 2.6)
        - prompt (str): Text prompt for the video
        - task (str): One of the five Seedance 2.5 task types (default: Text to Video)
        - mode (str): Normal, Draft, or Final (default: Normal; Normal only for Flash)
        - draft_task_id (str): Completed provider Draft task ID, required in Final mode
        - resolution (str): Output resolution (default: 720p, options: 480p, 720p, 1080p, 4k; Flash: 480p, 720p)
        - final_resolution (str): Final mode output resolution (default: 1080p, options: 1080p, 4k)
        - ratio (str): Output aspect ratio (default: adaptive)
        - duration (int): Video duration in seconds (4-30, or -1 to let the model choose)
        - generate_audio (bool): Generate audio with video (default: False)
        - output_format (str): Output container, mp4 or mov (default: mp4)
        - watermark (bool): Add an "AI Generated" watermark (default: False)
        - return_last_frame (bool): Also return the video's last frame as a PNG (default: False)
        - first_frame/last_frame: Optional frame images (First/Last Frame task only)
        - reference_images/reference_videos/reference_audio: Optional reference media

    Outputs:
        - generation_id (str): Griptape Cloud generation id
        - draft_task_id_output (str): Provider task ID for a completed Draft
        - provider_response (dict): Verbatim response from API
        - video_url (VideoUrlArtifact): Saved static video URL
        - last_frame_url (ImageUrlArtifact): Saved last frame, when return_last_frame is set
        - was_successful (bool): Whether generation succeeded
        - result_details (str): Details about the result or error
    """

    REFERENCE_ASSET_KINDS: ClassVar[dict[str, str]] = {
        REFERENCE_IMAGES_PARAMETER: ASSET_KIND_IMAGE,
        REFERENCE_VIDEOS_PARAMETER: ASSET_KIND_VIDEO,
        REFERENCE_AUDIO_PARAMETER: ASSET_KIND_AUDIO,
    }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._submitted_draft_generation_id: str | None = None
        # Set when a completed Draft's result carried no provider task ID, the one completed
        # outcome no Final can use. A result that merely failed to save can still be refreshed.
        self._draft_result_lacked_task_id = False
        self.category = "API Nodes"
        self.description = "Generate video via Seedance through Griptape Cloud model proxy"

        model_id_param = ParameterString(
            name="model_id",
            default_value=SEEDANCE_2_6_MODEL_ID,
            tooltip=(
                f"Model to use. {SEEDANCE_2_6_CAPABILITIES.display_name} is the default; it supports "
                f"{_join_choices(SEEDANCE_2_6_CAPABILITIES.resolutions)} only and has no Draft or Final mode. "
                f"{FLASH_CAPABILITIES.display_name} is faster and cheaper, supports "
                f"{_join_choices(FLASH_CAPABILITIES.resolutions)} only, takes fewer references, and has no "
                "Draft or Final mode."
            ),
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            ui_options={"display_name": "Model"},
        )
        self.add_parameter(model_id_param)
        # License-policy dropdown: the component adds Options + refresh Button traits and
        # marks the models the license denies; the proxy base refuses a denied selection.
        self._model_access = ModelAccessComponent(
            node=self,
            parameter=model_id_param,
            model_choices=list(SEEDANCE_MODEL_CAPABILITIES),
            default_model=SEEDANCE_2_6_MODEL_ID,
        )

        self.add_parameter(
            ParameterString(
                name="mode",
                default_value=GenerationMode.NORMAL,
                tooltip=(
                    "Normal generates a video in one step. Draft generates a 480p preview. "
                    "Final generates a 1080p or 4k video from a completed Draft task ID using the same "
                    "organisation and compatible credentials. Each step is billed separately; Draft IDs expire after 14 days. "
                    f"{SEEDANCE_2_6_CAPABILITIES.display_name} and {FLASH_CAPABILITIES.display_name} support Normal only."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"display_name": "Mode"},
                traits={Options(choices=[mode.value for mode in GenerationMode])},
            )
        )
        self.add_parameter(
            ParameterString(
                name="draft_task_id",
                default_value="",
                tooltip="Provider Draft task ID from a completed Draft, not the generation ID.",
                placeholder_text="Paste or connect the Draft Task ID from a Draft run",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"display_name": "Draft Task ID"},
            )
        )

        self.add_parameter(
            ParameterString(
                name="task",
                default_value=SeedanceTask.TEXT_TO_VIDEO,
                tooltip=(
                    "Which Seedance 2.5 task to run. The provider infers this from the media roles and the "
                    "prompt, and locks aspect ratio and duration per task, so choosing it here keeps the "
                    "settings and inputs consistent with what the provider accepts."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"display_name": "Task"},
                traits={Options(choices=[task.value for task in SeedanceTask])},
            )
        )

        prompt_parameter = ParameterString(
            name="prompt",
            tooltip=(
                "Text prompt for the video. Reference assets are addressed as @Image 1, @Video 1, @Audio 1 "
                "in the order of the reference lists."
            ),
            multiline=True,
            placeholder_text="Describe the video...",
            allow_output=False,
            ui_options={"display_name": "Prompt"},
        )
        self.add_parameter(prompt_parameter)
        prompt_parameter.set_badge(variant="tip", title="Prompt Tips", message=PROMPT_TIPS_MESSAGE)

        # First/Last Frame inputs
        self.add_parameter(
            ParameterImage(
                name="first_frame",
                default_value=None,
                tooltip="Optional first frame image",
                allowed_modes={ParameterMode.INPUT},
                hide_property=True,
                ui_options={"display_name": "First Frame"},
            )
        )

        self.add_parameter(
            ParameterImage(
                name="last_frame",
                default_value=None,
                tooltip="Optional last frame image",
                allowed_modes={ParameterMode.INPUT},
                hide_property=True,
                ui_options={"display_name": "Last Frame"},
            )
        )

        # Reference inputs
        self.add_parameter(
            ParameterList(
                name=REFERENCE_IMAGES_PARAMETER,
                item_converters=[
                    partial(normalize_artifact_input, artifact_type=ImageUrlArtifact, accepted_types=(ImageArtifact,))
                ],
                input_types=["ImageUrlArtifact", "ImageArtifact", "str", ASSET_REFERENCE_TYPE_NAMES[ASSET_KIND_IMAGE]],
                default_value=[],
                tooltip=(
                    f"Optional reference images (up to {MAX_REFERENCE_IMAGES}, or "
                    f"{FLASH_CAPABILITIES.max_reference_images} for Flash). "
                    "Connect a Seedance Human Reference Asset to register an image as a private asset."
                ),
                allowed_modes={ParameterMode.INPUT},
                ui_options={"display_name": "Reference Images", "expander": True, "hide_property": True},
                child_prefix="Reference Image",
                max_items=MAX_REFERENCE_IMAGES,
            )
        )

        reference_videos = ParameterList(
            name=REFERENCE_VIDEOS_PARAMETER,
            input_types=["VideoUrlArtifact", ASSET_REFERENCE_TYPE_NAMES[ASSET_KIND_VIDEO]],
            type="VideoUrlArtifact",
            default_value=[],
            tooltip=(
                f"Optional reference videos (up to {MAX_REFERENCE_VIDEOS}, or "
                f"{FLASH_CAPABILITIES.max_reference_videos} for Flash; 2-30s "
                "each and no more than 30s combined). Seedance only accepts public URLs or uploaded asset URLs for videos. Connect a "
                "Seedance Human Reference Asset to register a video as a private asset."
            ),
            allowed_modes={ParameterMode.INPUT},
            ui_options={"display_name": "Reference Videos", "expander": True, "hide_property": True},
            child_prefix="Reference Video",
            max_items=MAX_REFERENCE_VIDEOS,
        )
        self.add_parameter(reference_videos)
        reference_videos.set_badge(
            variant="cloud-upload",
            title="Media Upload",
            message=REFERENCE_VIDEO_UPLOAD_MESSAGE,
            hide_clear_button=False,
        )

        self.add_parameter(
            ParameterList(
                name=REFERENCE_AUDIO_PARAMETER,
                item_converters=[
                    partial(normalize_artifact_input, artifact_type=AudioUrlArtifact, accepted_types=(AudioArtifact,))
                ],
                input_types=["AudioArtifact", "AudioUrlArtifact", "str", ASSET_REFERENCE_TYPE_NAMES[ASSET_KIND_AUDIO]],
                default_value=[],
                tooltip=(
                    f"Optional reference audio (up to {MAX_REFERENCE_AUDIO} clips, or "
                    f"{FLASH_CAPABILITIES.max_reference_audio} for Flash; "
                    "2-30s each and no more than 30s combined). URLs, asset:// IDs, or base64/data URIs are supported. Seedance 2.5 accepts "
                    "audio without any image or video."
                ),
                allowed_modes={ParameterMode.INPUT},
                ui_options={"display_name": "Reference Audio", "expander": True, "hide_property": True},
                child_prefix="Reference Audio",
                max_items=MAX_REFERENCE_AUDIO,
            )
        )

        # Generation settings
        with ParameterGroup(name="Generation Settings") as settings_group:
            ParameterString(
                name="resolution",
                default_value=DEFAULT_RESOLUTION,
                tooltip=(
                    f"Output resolution: {_join_choices(tuple(RESOLUTION_CHOICES))}. "
                    f"{SEEDANCE_2_6_CAPABILITIES.display_name} supports "
                    f"{_join_choices(SEEDANCE_2_6_CAPABILITIES.resolutions)} only; {FLASH_CAPABILITIES.display_name} "
                    f"supports {_join_choices(FLASH_CAPABILITIES.resolutions)} only. {HEVC_TOOLTIP_NOTE}"
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=list(RESOLUTION_CHOICES))},
            )

            ParameterString(
                name="final_resolution",
                default_value=DEFAULT_FINAL_RESOLUTION,
                tooltip=(
                    "Resolution of the Final rendered from the Draft: 1080p or 4k. "
                    f"4k jobs can queue for a while. {HEVC_TOOLTIP_NOTE}"
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"display_name": "final resolution"},
                traits={Options(choices=list(FINAL_RESOLUTION_CHOICES))},
            )

            ParameterString(
                name="ratio",
                default_value="adaptive",
                tooltip=(
                    "Output aspect ratio. Locked to adaptive for First/Last Frame, Video Editing, and Video "
                    "Extension, where the output keeps the input's aspect ratio."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=list(ALL_RATIO_CHOICES))},
            )

            ParameterInt(
                name="duration",
                default_value=SMART_DURATION,
                tooltip=(
                    f"Video duration in seconds ({MIN_DURATION}-{MAX_DURATION}, or {SMART_DURATION} to let the "
                    f"model choose). Locked to {SMART_DURATION} for Video Editing, where the output matches the "
                    "edited video's duration."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=list(ALL_DURATION_CHOICES))},
            )

            ParameterBool(
                name="generate_audio",
                default_value=False,
                tooltip="Generate audio with video",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )

            ParameterString(
                name="output_format",
                default_value=DEFAULT_OUTPUT_FORMAT,
                tooltip=(
                    "Output container. mp4 is broadly compatible; mov preserves more color precision for "
                    "post-production and is recommended for video editing and extension."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=list(OUTPUT_FORMAT_CHOICES)), FileFormat(kind=FileFormatKind.VIDEO)},
            )

            ParameterBool(
                name="watermark",
                default_value=False,
                tooltip='Add an "AI Generated" watermark to the lower-right corner of the video',
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )

            ParameterBool(
                name="return_last_frame",
                default_value=False,
                tooltip=(
                    "Also return the video's last frame as a PNG. Useful for chaining runs: feed it into the "
                    "next generation's first frame to continue a sequence."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )

        self.add_node_element(settings_group)

        # BYOK-only: hidden on the Griptape account, where registration always happens per run.
        self.add_parameter(
            ParameterBool(
                name=AUTO_REGISTER_PARAMETER,
                default_value=False,
                tooltip=AUTO_REGISTER_TOOLTIP,
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"display_name": "Auto-Register References", "hide": True},
            )
        )
        self._update_auto_register_visibility()

        # Outputs
        self.add_parameter(
            ParameterString(
                name="draft_task_id_output",
                tooltip="Provider task ID of the completed Draft, for use in Final mode. Not the generation ID.",
                placeholder_text="Filled in when the Draft finishes. Connect to a Final node's Draft Task ID.",
                allowed_modes={ParameterMode.OUTPUT},
                settable=False,
                ui_options={"display_name": "Draft Task ID (for Final)"},
            )
        )
        self.add_parameter(
            ParameterDict(
                name="provider_response",
                tooltip="Verbatim response from API",
                allowed_modes={ParameterMode.OUTPUT},
                hide_property=True,
                hide=True,
            )
        )

        self.add_parameter(
            ParameterVideo(
                name="video_url",
                tooltip="Saved video as URL artifact",
                allowed_modes={ParameterMode.OUTPUT, ParameterMode.PROPERTY},
                settable=False,
                ui_options={"pulse_on_run": True},
            )
        )

        self.add_parameter(
            ParameterImage(
                name="last_frame_url",
                tooltip="Saved last frame of the generated video, when Return Last Frame is enabled",
                allowed_modes={ParameterMode.OUTPUT},
                settable=False,
                hide=True,
                ui_options={"display_name": "Last Frame Image"},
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

        # Set initial visibility
        self._update_parameter_visibility()

    @staticmethod
    def _default_output_filename(output_format: str) -> str:
        return f"{OUTPUT_FILENAME_BASE}.{output_format}"

    def _warn_if_value_will_be_replaced(self, param_name: str, value: Any) -> None:
        """Log a warning when a dropdown is about to swap ``value`` for its first choice.

        The ``Options`` trait replaces any value outside its choices with the first choice, with no
        message. That includes a value arriving over a connection, such as a ``4k`` resolution sent
        to Flash, so say what happened instead of letting the run quietly use something else.
        """
        if value is None:
            return
        parameter = self.get_parameter_by_name(param_name)
        if parameter is None:
            return
        options_traits = parameter.find_elements_by_type(Options)
        if not options_traits:
            return
        options = options_traits[0]
        if options.allow_custom or options.keep_unlisted or value in options.choices:
            return
        shown_value = str(value) if isinstance(value, str) else value  # a StrEnum member would repr as <Enum: 'x'>
        logger.warning(
            "%s: %r is not an available choice for %s, so %r was used instead. Choose one of: %s.",
            self.name,
            shown_value,
            param_name,
            options.choices[0],
            ", ".join(str(choice) for choice in options.choices),
        )

    def set_parameter_value(self, param_name: str, value: Any, **kwargs: Any) -> None:
        self._warn_if_value_will_be_replaced(param_name, value)
        super().set_parameter_value(param_name, value, **kwargs)
        if not kwargs.get("initial_setup", False):
            return
        # after_value_set is skipped during initial_setup (workflow load), but the UI still needs
        # to reflect the loaded task and output format.
        self._react_to_parameter_change(param_name, self.get_parameter_value(param_name), sync_only=True)

    def after_value_set(self, parameter: Any, value: Any) -> None:
        if parameter.name in FRAME_PARAMETERS:
            artifact = normalize_artifact_input(value, ImageUrlArtifact, accepted_types=(ImageArtifact,))
            if artifact != value:
                self.set_parameter_value(parameter.name, artifact)

        self._react_to_parameter_change(parameter.name, value, sync_only=False)
        return super().after_value_set(parameter, value)

    def _react_to_parameter_change(self, param_name: str, value: Any, *, sync_only: bool) -> None:
        if param_name in {"model_id", "mode", "task", "return_last_frame"}:
            self._update_parameter_visibility()

        if param_name == "output_format" and isinstance(value, str):
            if not sync_only:
                self._sync_output_filename(value)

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
        """Show the inputs that belong to the selected model and task, and lock the settings they constrain."""
        capabilities = _get_model_capabilities(self._get_api_model_id())
        mode_choices = (
            [mode.value for mode in GenerationMode] if capabilities.supports_draft else [GenerationMode.NORMAL.value]
        )
        self._update_option_choices_for_task("mode", mode_choices, fallback=GenerationMode.NORMAL)
        self._update_option_choices_for_task("resolution", list(capabilities.resolutions), fallback=DEFAULT_RESOLUTION)

        mode = self.get_parameter_value("mode") or GenerationMode.NORMAL
        is_final = mode == GenerationMode.FINAL
        task = self.get_parameter_value("task") or SeedanceTask.TEXT_TO_VIDEO
        constraints = _get_task_constraints(task)

        if is_final:
            self.show_parameter_by_name(["draft_task_id", "final_resolution"])
            self.hide_parameter_by_name(["task", "prompt", "ratio", "duration", "generate_audio"])
        else:
            self.hide_parameter_by_name(["draft_task_id", "final_resolution"])
            self.show_parameter_by_name(["task", "prompt", "ratio", "duration", "generate_audio"])

        if mode == GenerationMode.NORMAL:
            self.show_parameter_by_name(["resolution"])
        else:
            self.hide_parameter_by_name(["resolution"])

        if mode == GenerationMode.DRAFT or self.parameter_output_values.get("draft_task_id_output"):
            self.show_parameter_by_name(["draft_task_id_output"])
        else:
            self.hide_parameter_by_name(["draft_task_id_output"])

        if not is_final and constraints.allows_frames:
            self.show_parameter_by_name(list(FRAME_PARAMETERS))
        else:
            self.hide_parameter_by_name(list(FRAME_PARAMETERS))

        if not is_final and constraints.allows_references:
            self.show_parameter_by_name(list(REFERENCE_PARAMETERS))
        else:
            self.hide_parameter_by_name(list(REFERENCE_PARAMETERS))

        if not is_final:
            self._update_option_choices_for_task("ratio", list(constraints.ratio_choices), fallback="adaptive")
            self._update_option_choices_for_task(
                "duration", list(constraints.duration_choices), fallback=SMART_DURATION
            )

        if self.get_parameter_value("return_last_frame"):
            self.show_parameter_by_name(["last_frame_url", "last_frame_file"])
        else:
            self.hide_parameter_by_name(["last_frame_url", "last_frame_file"])

    def _update_option_choices_for_task(self, parameter_name: str, choices: list[Any], *, fallback: Any) -> None:
        """Narrow a parameter's Options to the accepted values, coercing an invalid current value."""
        parameter = self.get_parameter_by_name(parameter_name)
        if parameter is None:
            return

        options_traits = parameter.find_elements_by_type(Options)
        if not options_traits:
            return
        options_traits[0].choices = choices
        # A saved workflow replays ui_options into the parameter's stored dict on load, where
        # "simple_dropdown" shadows the trait's choices. Writing the key through ui_options keeps
        # the stored copy in sync (and notifies the UI); updating the trait alone leaves the
        # dropdown stuck at the save-time choices after a reload.
        parameter.update_ui_options_key("simple_dropdown", choices)

        current_value = self.get_parameter_value(parameter_name)
        if current_value not in choices:
            logger.warning(
                "%s: %r is not available with the current settings, so %s was reset to %r.",
                self.name,
                current_value,
                parameter_name,
                fallback,
            )
            self.set_parameter_value(parameter_name, fallback)

    async def _submit_generation(
        self, payload: dict[str, Any], headers: dict[str, str], api_model_id: str
    ) -> str | None:
        self._submitted_draft_generation_id = None
        generation_id = await super()._submit_generation(payload, headers, api_model_id)
        if generation_id and payload.get("draft") is True:
            self._submitted_draft_generation_id = generation_id
        return generation_id

    async def _process_generation(self) -> None:
        self._submitted_draft_generation_id = None
        self._draft_result_lacked_task_id = False
        self._pending_asset_uploads = []
        self._registration_only_uploads = []
        self.parameter_output_values["draft_task_id_output"] = ""
        try:
            await super()._process_generation()
        finally:
            keep_uploads = self._draft_may_render_a_final()
            if keep_uploads and self._pending_asset_uploads:
                self._log(f"{self.name} keeping this Draft's reference uploads so a Final can render from it")
            await self._cleanup_pending_asset_uploads(keep_uploads=keep_uploads)

    def _draft_may_render_a_final(self) -> bool:
        """Whether this run submitted a Draft that a Final might still render from.

        A Final carries only the Draft's task ID, and the provider can fetch the Draft's reference
        URLs again when it renders it, so deleting them made those Finals fail with
        InvalidParameter (#1148). Decided from what was submitted, not what came back: a Draft
        whose polling timed out or was cancelled after it started can still complete, and a
        completed Draft whose video could not be saved can still be retrieved; in both cases
        Refresh then fills in the task ID. Only a Draft known to be unusable gives its uploads up.
        """
        if self._submitted_draft_generation_id is None:
            return False
        match self.parameter_output_values.get("generation_status"):
            case griptape_proxy_node.STATUS_COMPLETED:
                return not self._draft_result_lacked_task_id
            case (
                griptape_proxy_node.STATUS_FAILED
                | griptape_proxy_node.STATUS_ERRORED
                | griptape_proxy_node.STATUS_CANCELLED
            ):
                return False
            case _:
                return True

    def validate_before_node_run(self) -> list[Exception] | None:
        """Validate parameters before execution."""
        exceptions = super().validate_before_node_run() or []

        try:
            self._validate_parameters(self._get_parameters())
        except ValueError as e:
            exceptions.append(e)

        if exceptions:
            self.parameter_output_values["draft_task_id_output"] = ""
        return exceptions if exceptions else None

    def _get_parameters(self) -> dict[str, Any]:
        mode = self.get_parameter_value("mode") or GenerationMode.NORMAL
        if mode == GenerationMode.FINAL:
            return {
                "model_id": self._get_api_model_id(),
                "mode": mode,
                "draft_task_id": self.get_parameter_value("draft_task_id"),
                "final_resolution": self.get_parameter_value("final_resolution") or DEFAULT_FINAL_RESOLUTION,
                "output_format": self.get_parameter_value("output_format") or DEFAULT_OUTPUT_FORMAT,
                "watermark": self.get_parameter_value("watermark"),
                "return_last_frame": self.get_parameter_value("return_last_frame"),
            }

        first_frame = normalize_artifact_input(
            self.get_parameter_value("first_frame"),
            ImageUrlArtifact,
            accepted_types=(ImageArtifact,),
        )
        last_frame = normalize_artifact_input(
            self.get_parameter_value("last_frame"),
            ImageUrlArtifact,
            accepted_types=(ImageArtifact,),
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
            "mode": self.get_parameter_value("mode") or GenerationMode.NORMAL,
            "draft_task_id": self.get_parameter_value("draft_task_id"),
            "prompt": self.get_parameter_value("prompt") or "",
            "task": self.get_parameter_value("task") or SeedanceTask.TEXT_TO_VIDEO,
            "resolution": self.get_parameter_value("resolution") or DEFAULT_RESOLUTION,
            "ratio": self.get_parameter_value("ratio") or "adaptive",
            "duration": self.get_parameter_value("duration"),
            "generate_audio": self.get_parameter_value("generate_audio"),
            "output_format": self.get_parameter_value("output_format") or DEFAULT_OUTPUT_FORMAT,
            "watermark": self.get_parameter_value("watermark"),
            "return_last_frame": self.get_parameter_value("return_last_frame"),
            "first_frame": first_frame,
            "last_frame": last_frame,
            REFERENCE_IMAGES_PARAMETER: normalized_reference_images,
            # An empty list slot yields a falsy child value; drop those so counts and @Video N
            # ordering reflect only the videos actually connected.
            REFERENCE_VIDEOS_PARAMETER: [
                value for value in self.get_parameter_value(REFERENCE_VIDEOS_PARAMETER) or [] if value
            ],
            REFERENCE_AUDIO_PARAMETER: normalized_reference_audio,
        }

    def _validate_parameters(self, params: dict[str, Any]) -> None:
        """Validate the model, the task, its media inputs, and its ratio/duration constraints."""
        model_id = params["model_id"]
        if model_id not in SEEDANCE_MODEL_CAPABILITIES:
            supported = ", ".join(SEEDANCE_MODEL_CAPABILITIES)
            msg = f"Unknown model {model_id!r}. Supported models: {supported}."
            raise ValueError(msg)
        capabilities = SEEDANCE_MODEL_CAPABILITIES[model_id]

        mode = params["mode"]
        if mode not in set(GenerationMode):
            msg = f"Unknown mode {mode!r}. Choose Normal, Draft, or Final."
            raise ValueError(msg)
        if mode != GenerationMode.NORMAL and not capabilities.supports_draft:
            msg = f"{_model_display_name(model_id)} does not support {mode} mode. Use Normal, or switch the model."
            raise ValueError(msg)
        if mode == GenerationMode.FINAL:
            draft_task_id = params.get("draft_task_id")
            if not isinstance(draft_task_id, str) or not draft_task_id.strip():
                msg = "Final mode requires a completed provider Draft Task ID."
                raise ValueError(msg)
            final_resolution = params.get("final_resolution")
            if final_resolution not in FINAL_RESOLUTION_CHOICES:
                accepted = ", ".join(FINAL_RESOLUTION_CHOICES)
                msg = f"A Seedance 2.5 Final supports resolution {accepted}, got {final_resolution!r}."
                raise ValueError(msg)
            return

        task = params["task"]
        if task not in set(SeedanceTask):
            supported = ", ".join(member.value for member in SeedanceTask)
            msg = f"Unknown task {task!r}. Supported tasks: {supported}."
            raise ValueError(msg)

        constraints = TASK_CONSTRAINTS[SeedanceTask(task)]

        self._validate_media_matches_task(params, task, constraints)
        self._validate_reference_counts(params, capabilities)
        self._validate_trigger_keywords(params, task, constraints)
        if mode == GenerationMode.NORMAL:
            self._validate_resolution(params, capabilities)
        self._validate_ratio_and_duration(params, task, constraints)

        # Account match and LivenessFace-needs-BYOK, before the per-kind check.
        self._validate_private_asset_account(params)
        self._validate_auto_register(params)
        self._validate_byok_asset_credential(params)

        # Private-asset reference kind must match the receiving input (early feedback; the
        # authoritative check happens at build time in _append_private_asset).
        if self._private_assets_active():
            self._validate_private_asset_kinds(params)

    def _validate_media_matches_task(self, params: dict[str, Any], task: str, constraints: TaskConstraints) -> None:
        """Raise if media is connected to inputs the selected task does not use."""
        has_frames = any(params.get(name) is not None for name in FRAME_PARAMETERS)
        has_references = any(params.get(name) for name in REFERENCE_PARAMETERS)

        if has_frames and not constraints.allows_frames:
            msg = (
                f"first_frame/last_frame inputs are only used by the "
                f"{SeedanceTask.FIRST_LAST_FRAME.value} task. Switch the task to "
                f"{SeedanceTask.FIRST_LAST_FRAME.value}, or clear the frame inputs."
            )
            raise ValueError(msg)

        if has_references and not constraints.allows_references:
            reference_tasks = ", ".join(
                member.value for member in SeedanceTask if TASK_CONSTRAINTS[member].allows_references
            )
            msg = (
                f"The reference image/video/audio inputs are only used by the "
                f"{reference_tasks} tasks. Switch the task, or clear the reference inputs."
            )
            raise ValueError(msg)

        if constraints.requires_reference_video and not params.get(REFERENCE_VIDEOS_PARAMETER):
            msg = (
                f"The {task} task requires at least one reference video — the video to "
                f"{'edit' if task == SeedanceTask.VIDEO_EDITING else 'extend'}. Connect a video to "
                "Reference Videos, or switch the task."
            )
            raise ValueError(msg)

        # The provider defines a reference task as content carrying at least one reference asset. With
        # none, the request is a text-to-video that contradicts the declared task type.
        if constraints.omni_reference_task_type == OmniReferenceTaskType.REFERENCE and not has_references:
            msg = (
                f"The {task} task requires at least one reference image, video, or audio "
                f"input. Connect a reference, or switch the task to {SeedanceTask.TEXT_TO_VIDEO.value}."
            )
            raise ValueError(msg)

    def _validate_reference_counts(self, params: dict[str, Any], capabilities: SeedanceModelCapabilities) -> None:
        """Raise if any reference list exceeds the selected model's cap for that kind.

        Each model's per-kind caps sum to its ``max_total_references`` (a test pins this for every
        row), so satisfying all three also satisfies the total; there is no separate total check.
        """
        caps = {
            REFERENCE_IMAGES_PARAMETER: (capabilities.max_reference_images, "reference images"),
            REFERENCE_VIDEOS_PARAMETER: (capabilities.max_reference_videos, "reference videos"),
            REFERENCE_AUDIO_PARAMETER: (capabilities.max_reference_audio, "reference audio clips"),
        }
        model_name = _model_display_name(params["model_id"])
        for parameter_name, (cap, label) in caps.items():
            count = len(params.get(parameter_name) or [])
            if count > cap:
                msg = f"{model_name} supports up to {cap} {label}, got {count}."
                raise ValueError(msg)

    def _validate_trigger_keywords(self, params: dict[str, Any], task: str, constraints: TaskConstraints) -> None:
        """Raise if the prompt lacks a keyword the provider needs to classify this task.

        Declaring the task through ``omni_reference_task_type`` does not remove this check: the
        provider still derives the task from the prompt's intent while processing, and fails the
        task asynchronously if its own reading disagrees with what the node declared.
        """
        if not constraints.trigger_keywords:
            return

        prompt = (params.get("prompt") or "").lower()
        if any(keyword in prompt for keyword in constraints.trigger_keywords):
            return

        keywords = ", ".join(constraints.trigger_keywords)
        msg = (
            f"The {task} task is inferred from the prompt, which must say what to do to the "
            f"reference video. Include at least one of: {keywords}."
        )
        raise ValueError(msg)

    def _validate_resolution(self, params: dict[str, Any], capabilities: SeedanceModelCapabilities) -> None:
        """Raise if resolution is outside what the selected model accepts.

        The dropdown is already restricted to the supported values, but the value can arrive over a
        connection. Resolution depends on the model only; every task supports all of a model's tiers.
        """
        resolution = params.get("resolution")
        if resolution not in capabilities.resolutions:
            accepted = ", ".join(capabilities.resolutions)
            msg = f"{_model_display_name(params['model_id'])} supports resolution {accepted}, got {resolution!r}."
            raise ValueError(msg)

    def _validate_ratio_and_duration(self, params: dict[str, Any], task: str, constraints: TaskConstraints) -> None:
        """Raise if ratio or duration is outside what the provider accepts for this task.

        The dropdowns are already narrowed per task, but either value can arrive over a connection.
        """
        ratio = params.get("ratio")
        if ratio not in constraints.ratio_choices:
            accepted = ", ".join(constraints.ratio_choices)
            msg = (
                f"The {task} task only supports ratio {accepted}, got {ratio!r}. "
                "The output keeps the aspect ratio of its input."
            )
            raise ValueError(msg)

        duration = params.get("duration")
        if duration is None:
            return
        if duration not in constraints.duration_choices:
            if constraints.duration_choices == SMART_ONLY_DURATION_CHOICES:
                msg = (
                    f"The {task} task only supports duration {SMART_DURATION}, got {duration}. "
                    "The output duration matches the input video."
                )
            else:
                msg = (
                    f"Seedance 2.5 supports duration between {MIN_DURATION}-{MAX_DURATION} seconds "
                    f"or {SMART_DURATION} to let the model choose, got {duration}."
                )
            raise ValueError(msg)

    def _iter_reference_asset_checks(self, params: dict[str, Any]) -> list[tuple[Any, str]]:
        """List (reference value, expected kind) pairs across all reference inputs."""
        return [
            (item, asset_kind)
            for parameter_name, asset_kind in self.REFERENCE_ASSET_KINDS.items()
            for item in params.get(parameter_name) or []
        ]

    def _validate_private_asset_kinds(self, params: dict[str, Any]) -> None:
        """Raise if a private-asset reference's kind doesn't match its receiving input."""
        for value, expected_kind in self._iter_reference_asset_checks(params):
            if is_provider_asset_reference(value):
                actual_kind = get_provider_asset_kind(value)
                if actual_kind != expected_kind:
                    msg = (
                        f"A {actual_kind or 'unknown'} private-asset reference is connected to a "
                        f"{expected_kind} reference input. Set the Seedance Human Reference Asset's Asset Kind "
                        f"to {expected_kind}, or connect it to the matching reference input."
                    )
                    raise ValueError(msg)

    def _private_assets_active(self) -> bool:
        """Whether private-asset registration applies for this run: the model must support it.

        Registration itself (`_append_private_asset`) works on either account, Griptape or BYOK.
        """
        return SUPPORTS_PRIVATE_ASSETS

    async def _build_payload(self) -> dict[str, Any]:
        """Build the request payload for the Seedance 2.5 API."""
        params = self._get_parameters()
        self._validate_parameters(params)
        if params["mode"] == GenerationMode.FINAL:
            return {
                "model": params["model_id"],
                "resolution": params["final_resolution"],
                "content": [{"type": "draft_task", "draft_task": {"id": params["draft_task_id"].strip()}}],
                "output_format": params["output_format"],
                "watermark": bool(params["watermark"]),
                "return_last_frame": bool(params["return_last_frame"]),
            }

        self._log(
            f"{self.name} parameter summary: "
            f"model_id={params['model_id']}, "
            f"task={params['task']}, "
            f"first_frame_present={params['first_frame'] is not None}, "
            f"last_frame_present={params['last_frame'] is not None}, "
            f"reference_images={len(params[REFERENCE_IMAGES_PARAMETER])}, "
            f"reference_videos={len(params[REFERENCE_VIDEOS_PARAMETER])}, "
            f"reference_audio={len(params[REFERENCE_AUDIO_PARAMETER])}"
        )

        payload: dict[str, Any] = {"model": params["model_id"]}
        if params["mode"] == GenerationMode.DRAFT:
            payload["draft"] = True
            payload["resolution"] = DRAFT_RESOLUTION
        elif params["resolution"]:
            payload["resolution"] = params["resolution"]
        if params["ratio"]:
            payload["ratio"] = params["ratio"]
        if params["duration"] is not None:
            payload["duration"] = int(params["duration"])
        if params["generate_audio"] is not None:
            payload["generate_audio"] = bool(params["generate_audio"])
        if params["output_format"]:
            payload["output_format"] = params["output_format"]
        if params["watermark"] is not None:
            payload["watermark"] = bool(params["watermark"])
        if params["return_last_frame"] is not None:
            payload["return_last_frame"] = bool(params["return_last_frame"])

        # Declaring the reference subtask makes the provider check that subtask's ratio/duration
        # constraints at submission instead of after the task queues, and stops it reclassifying a
        # reference request as an edit or extension because of incidental prompt wording.
        if omni_task_type := _get_task_constraints(params["task"]).omni_reference_task_type:
            payload["omni_reference_task_type"] = omni_task_type

        content_list: list[dict[str, Any]] = [{"type": "text", "text": params["prompt"].strip()}]
        await self._add_media_inputs_async(content_list, params)
        payload["content"] = content_list

        return payload

    async def _add_media_inputs_async(self, content_list: list[dict[str, Any]], params: dict[str, Any]) -> None:
        """Append the selected task's media entries to the content list.

        List order matters: it is what ``@Image N`` / ``@Video N`` / ``@Audio N`` in the prompt
        resolve against.
        """
        task = SeedanceTask(params["task"])
        constraints = TASK_CONSTRAINTS[task]

        if constraints.allows_frames:
            self._log(f"{self.name} building first/last-frame content")
            for parameter_name in FRAME_PARAMETERS:
                frame_url = await self._prepare_frame_url_async(params[parameter_name], frame_label=parameter_name)
                if frame_url:
                    content_list.append({"type": "image_url", "image_url": {"url": frame_url}, "role": parameter_name})
            return

        if not constraints.allows_references:
            self._log(f"{self.name} text-only task, no media inputs")
            return

        self._log(f"{self.name} building multimodal reference content for {task.value}")
        supports_assets = self._private_assets_active()
        order_log: list[str] = []

        for ref_image in params[REFERENCE_IMAGES_PARAMETER]:
            idx = next_reference_number(content_list, "reference_image")
            if supports_assets and is_provider_asset_reference(ref_image):
                asset_url = await self._append_private_asset(
                    ref_image, expected_kind=ASSET_KIND_IMAGE, label=f"reference image {idx}"
                )
                content_list.append({"type": "image_url", "image_url": {"url": asset_url}, "role": "reference_image"})
                order_log.append(f"Image {idx}: private asset")
            else:
                ref_url = await self._prepare_frame_url_async(ref_image, frame_label="reference_image")
                if ref_url:
                    content_list.append({"type": "image_url", "image_url": {"url": ref_url}, "role": "reference_image"})
                    order_log.append(f"Image {idx}: reference")

        for ref_video in params[REFERENCE_VIDEOS_PARAMETER]:
            idx = next_reference_number(content_list, "reference_video")
            if supports_assets and is_provider_asset_reference(ref_video):
                asset_url = await self._append_private_asset(
                    ref_video, expected_kind=ASSET_KIND_VIDEO, label=f"reference video {idx}"
                )
                content_list.append({"type": "video_url", "video_url": {"url": asset_url}, "role": "reference_video"})
                order_log.append(f"Video {idx}: private asset")
            else:
                video_url = await self._get_reference_video_url(ref_video, label=f"reference video {idx}")
                content_list.append({"type": "video_url", "video_url": {"url": video_url}, "role": "reference_video"})
                order_log.append(f"Video {idx}: reference")

        for ref_audio in params[REFERENCE_AUDIO_PARAMETER]:
            idx = next_reference_number(content_list, "reference_audio")
            if supports_assets and is_provider_asset_reference(ref_audio):
                asset_url = await self._append_private_asset(
                    ref_audio, expected_kind=ASSET_KIND_AUDIO, label=f"reference audio {idx}"
                )
                content_list.append({"type": "audio_url", "audio_url": {"url": asset_url}, "role": "reference_audio"})
                order_log.append(f"Audio {idx}: private asset")
            else:
                audio_url = await self._prepare_audio_url_async(ref_audio, audio_label="reference_audio")
                if audio_url:
                    content_list.append(
                        {"type": "audio_url", "audio_url": {"url": audio_url}, "role": "reference_audio"}
                    )
                    order_log.append(f"Audio {idx}: reference")

        if order_log:
            self._log(f"{self.name} resolved reference order: " + "; ".join(order_log))

    async def _get_reference_video_url(self, value: Any, *, label: str) -> str:
        """Resolve one reference video to a URL Seedance can fetch.

        Public URLs and ``asset://`` IDs pass through; anything else is uploaded to Griptape Cloud
        static storage for a temporary public URL, because Seedance does not accept video base64.
        """
        direct_url = coerce_video_url(value)
        if direct_url:
            return direct_url

        try:
            public_url = await self._resolve_public_url_for_media(value, artifact_type="VideoUrlArtifact")
        except Exception as e:
            msg = f"Could not prepare a public URL for {label}: {e}"
            raise ValueError(msg) from e

        coerced_url = coerce_video_url(public_url)
        if not coerced_url:
            msg = (
                f"{label} only supports public URLs, uploaded asset URLs, or asset:// IDs. "
                "Seedance 2.5 does not accept video base64."
            )
            raise ValueError(msg)
        return coerced_url

    async def _parse_result(self, result_json: dict[str, Any], generation_id: str) -> None:
        """Save the hosted video, then the last frame the provider returned beside it.

        Only the video is hosted by the proxy; the last frame stays on provider parsing.
        """
        self.parameter_output_values["draft_task_id_output"] = ""
        if not await self._save_generated_media(
            generation_id,
            "video_url",
            lambda v, n: VideoUrlArtifact(value=v, name=n),
            kind=ArtifactKind.VIDEO,
        ):
            return

        draft_marker = result_json.get("draft")
        # The provider documents this flag but does not state that it is always
        # present. Only fall back to this node's own submission of the same job.
        is_submitted_draft = generation_id == self._submitted_draft_generation_id
        if draft_marker is True or ("draft" not in result_json and is_submitted_draft):
            provider_id = result_json.get("id")
            if not isinstance(provider_id, str) or not provider_id.strip():
                self._draft_result_lacked_task_id = True
                self._set_status_results(
                    was_successful=False,
                    result_details="The completed Draft did not include a provider task ID; it cannot be used in Final mode.",
                )
                return
            self.parameter_output_values["draft_task_id_output"] = provider_id.strip()
        self._update_parameter_visibility()

        if self.get_parameter_value("return_last_frame"):
            await self._save_last_frame(result_json)

    async def _refresh_async(self) -> None:
        # Refresh can retrieve a different generation from the node's currently selected mode.
        self.parameter_output_values["draft_task_id_output"] = ""
        await super()._refresh_async()
        self._update_parameter_visibility()

    async def _save_last_frame(self, result_json: dict[str, Any]) -> None:
        """Download the returned last frame, if any, into its own project file.

        The video has already been saved at this point, so a missing or unretrievable last frame is
        logged and leaves ``last_frame_url`` unset rather than failing the whole node.
        """
        content = result_json.get("content")
        last_frame_url = content.get("last_frame_url") if isinstance(content, dict) else None
        if not isinstance(last_frame_url, str) or not last_frame_url:
            self._log(f"{self.name} return_last_frame was requested but the response contained no last frame URL")
            return

        try:
            frame_bytes = await self._download_bytes_from_url(last_frame_url)
            dest = self._last_frame_file.build_file()
            saved = await dest.awrite_bytes(frame_bytes)
        except Exception as e:
            self._log(f"{self.name} failed to retrieve the last frame from {last_frame_url}: {e}")
            return

        self.parameter_output_values["last_frame_url"] = ImageUrlArtifact(value=saved.location, name=saved.name)
        self._log(f"{self.name} saved last frame as {saved.name}")

    def _set_safe_defaults(self) -> None:
        """Clear all output parameters on error."""
        self.parameter_output_values["generation_id"] = ""
        self.parameter_output_values["draft_task_id_output"] = ""
        self.parameter_output_values["provider_response"] = None
        self.parameter_output_values["video_url"] = None
        self.parameter_output_values["last_frame_url"] = None
