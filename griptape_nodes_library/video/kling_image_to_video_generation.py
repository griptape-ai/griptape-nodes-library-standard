from __future__ import annotations

import functools
import json
import logging
import re
from contextlib import suppress
from decimal import Decimal, InvalidOperation
from typing import Any, ClassVar

from griptape.artifacts import ImageArtifact, ImageUrlArtifact
from griptape.artifacts.video_url_artifact import VideoUrlArtifact
from griptape_nodes.exe_types.core_types import Parameter, ParameterGroup, ParameterList, ParameterMode
from griptape_nodes.exe_types.param_components.model_access_component import ModelAccessComponent
from griptape_nodes.exe_types.param_components.project_file_parameter import ProjectFileParameter
from griptape_nodes.exe_types.param_types.parameter_bool import ParameterBool
from griptape_nodes.exe_types.param_types.parameter_dict import ParameterDict
from griptape_nodes.exe_types.param_types.parameter_float import ParameterFloat
from griptape_nodes.exe_types.param_types.parameter_image import ParameterImage
from griptape_nodes.exe_types.param_types.parameter_int import ParameterInt
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.exe_types.param_types.parameter_video import ParameterVideo
from griptape_nodes.exe_types.validators import AllowedFormats, AspectRatioRange, MaxFileSize, SideRange
from griptape_nodes.traits.options import Options
from griptape_nodes.traits.widget import Widget
from griptape_nodes.utils.artifact_normalization import normalize_artifact_input

from griptape_nodes_library.media import prepare_media_data_uri
from griptape_nodes_library.proxy import ArtifactKind, GriptapeProxyNode
from griptape_nodes_library.video import kling_4

logger = logging.getLogger("griptape_nodes")

__all__ = ["KlingImageToVideoGeneration"]

# Constants
MAX_PROMPT_LENGTH = 2500

# Kling's documented limits for the Start Frame (`image`) and End Frame (`image_tail`) on
# POST /v1/videos/image2video: "Supported image formats: .jpg / .jpeg / .png" and
# "File size: ≤10MB, dimensions: min 300px, aspect ratio: 1:2.5 ~ 2.5:1". The aspect ratio is
# stated for `image` only.
# https://kling.ai/document-api/api/video/image-to-video
INPUT_LIMITS_URL = "https://kling.ai/document-api/api/video/image-to-video"
END_FRAME_LIMITS = (
    AllowedFormats("image/jpeg", "image/png"),
    MaxFileSize(10 * 1024 * 1024),
    SideRange(min=300),
)
START_FRAME_LIMITS = (*END_FRAME_LIMITS, AspectRatioRange("1:2.5", "2.5:1"))
# Static Mask (`static_mask`): "same format requirements as image field". The page states only the
# format for it, so only the format is checked.
STATIC_MASK_LIMITS = (AllowedFormats("image/jpeg", "image/png"),)
DEFAULT_DURATION_5S = 5
MAX_MULTI_PROMPT_COUNT = 6
V3_MODEL_ID = "kling-v3"
MODE_STD = "std"
MODE_PRO = "pro"
MODE_4K = "4k"
BASE_MODE_CHOICES = [MODE_STD, MODE_PRO]
V3_MODE_CHOICES = [MODE_STD, MODE_PRO, MODE_4K]
DEFAULT_MODE = MODE_PRO
DEFAULT_MULTI_SHOTS = [{"name": "Shot1", "duration": 5, "description": ""}]


class KlingImageToVideoGeneration(GriptapeProxyNode):
    """Generate a video from an image using Kling AI models via Griptape Cloud model proxy.

    Inputs:
        - image (ImageArtifact|ImageUrlArtifact|str): Start frame image (required)
        - image_tail (ImageArtifact|ImageUrlArtifact|str): End frame image (optional, pro mode only)
        - model_name (str): Model to use (default: Kling v3.0)
        - multi_shot (bool): Enable multi-shot mode (Kling v3.0 only)
        - shot_type (str): Multi-shot type (customize/intelligence, Kling v3.0 only when multi_shot=true)
        - prompt (str): Text prompt for video generation (max 2500 chars)
        - negative_prompt (str): Negative text prompt (max 2500 chars)
        - cfg_scale (float): Flexibility in video generation (0-1)
        - mode (str): Video generation mode (std: Standard, pro: Professional)
        - duration (int): Video length in seconds
        - sound (str): Generate native audio with the video (Kling v2.6 only)
        - static_mask (ImageArtifact|ImageUrlArtifact|str): Static mask for brush application
        - dynamic_masks (str): JSON string for dynamic brush configuration
        (Always polls for result: 5s interval, 20 min timeout)

    Outputs:
        - generation_id (str): Griptape Cloud generation id
        - provider_response (dict): Verbatim response from API (latest polling response)
        - video_url (VideoUrlArtifact): Saved static video URL
        - video_id (str): The Kling AI video ID
        - was_successful (bool): Whether the generation succeeded
        - result_details (str): Details about the generation result or error
    """

    # Migrates old display labels and catalog keys to provider IDs. Image-to-video
    # models Kling has retired resolve to v2.6 so saved 5/10s durations still work.
    LEGACY_MODEL_VALUES: ClassVar[dict[str, str]] = {
        "Kling v1": "kling-v2-6",
        "Kling v1.5": "kling-v2-6",
        "Kling v1.6": "kling-v2-6",
        "Kling v2 Master": "kling-v2-6",
        "Kling v2.1": "kling-v2-6",
        "Kling v2.1 Master": "kling-v2-6",
        "Kling v2.5 Turbo": "kling-v2-5-turbo",
        "Kling v2.6": "kling-v2-6",
        "Kling v3.0": "kling-v3",
        "gtc_kling_v1": "kling-v2-6",
        "gtc_kling_v1_5": "kling-v2-6",
        "gtc_kling_v1_6": "kling-v2-6",
        "gtc_kling_v2_1": "kling-v2-6",
        "gtc_kling_v2_1_master": "kling-v2-6",
        "gtc_kling_v2_5_turbo": "kling-v2-5-turbo",
        "gtc_kling_v2_6": "kling-v2-6",
        "gtc_kling_v2_master": "kling-v2-6",
        "gtc_kling_v3": "kling-v3",
        "kling-v1": "kling-v2-6",
        "kling-v1-5": "kling-v2-6",
        "kling-v1-6": "kling-v2-6",
        "kling-v2-1": "kling-v2-6",
        "kling-v2-1-master": "kling-v2-6",
        "kling-v2-master": "kling-v2-6",
    }

    # Model capability definitions
    # modes: [] means no mode selection (model has a single fixed quality tier)
    MODEL_CAPABILITIES: ClassVar[dict[str, Any]] = {
        kling_4.KLING_4_5: {
            "modes": [],
            "durations": kling_4.KLING_4_CAPABILITIES[kling_4.KLING_4_5].durations,
            "supports_sound": False,
            "supports_tail_frame": True,
        },
        kling_4.KLING_4_0: {
            "modes": [],
            "durations": kling_4.KLING_4_CAPABILITIES[kling_4.KLING_4_0].durations,
            "supports_sound": False,
            "supports_tail_frame": True,
        },
        kling_4.KLING_4_0_FLASH: {
            "modes": [],
            "durations": kling_4.KLING_4_CAPABILITIES[kling_4.KLING_4_0_FLASH].durations,
            "supports_sound": False,
            "supports_tail_frame": False,
        },
        "kling-v3": {
            "modes": V3_MODE_CHOICES,
            "durations": list(range(3, 16)),
            "supports_sound": False,
            "supports_tail_frame": True,
            "supports_multi_shot": True,
        },
        "kling-v2-5-turbo": {
            "modes": BASE_MODE_CHOICES,
            "durations": [5, 10],
            "supports_sound": False,
            "supports_tail_frame": True,  # pro mode only
        },
        "kling-v2-6": {
            "modes": BASE_MODE_CHOICES,
            "durations": [5, 10],
            "supports_sound": True,
            "supports_tail_frame": True,  # pro mode only, no audio
        },
    }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        # INPUTS / PROPERTIES
        model_name_param = ParameterString(
            name="model_name",
            default_value="kling-v3",
            tooltip="Model Name for generation",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            ui_options={"display_name": "Model"},
        )
        self.add_parameter(model_name_param)
        # License-policy dropdown: the component adds Options + refresh Button traits and
        # marks the models the license denies; the proxy base refuses a denied selection.
        self._model_access = ModelAccessComponent(
            node=self,
            parameter=model_name_param,
            model_choices=[
                kling_4.KLING_4_5,
                kling_4.KLING_4_0,
                kling_4.KLING_4_0_FLASH,
                "kling-v3",
                "kling-v2-6",
                "kling-v2-5-turbo",
            ],
            default_model="kling-v3",
            deprecated_values=self.LEGACY_MODEL_VALUES,
        )
        # Restored workflows replay their saved dropdown after construction, including
        # retired choices. Repair it after the component migrates the stored value.
        model_name_param.add_converter(self._repair_replayed_model_dropdown)

        # Prompts
        self.add_parameter(
            ParameterBool(
                name="multi_shot",
                default_value=False,
                tooltip="Enable multi-shot mode (Kling v3.0 only).",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"display_name": "multi shot", "hide": True},
            )
        )
        self.add_parameter(
            ParameterString(
                name="shot_type",
                default_value="customize",
                tooltip="Multi-shot type: customize uses per-shot prompts, intelligence auto-generates shots from prompt.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=["customize", "intelligence"])},
                ui_options={"display_name": "shot type", "hide": True},
            )
        )
        self.add_parameter(
            ParameterString(
                name="prompt",
                default_value="",
                tooltip="Positive text prompt (max 2500 chars)",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"multiline": True, "placeholder_text": "Describe the desired video content..."},
            )
        )
        self.add_parameter(
            Parameter(
                name="shots",
                input_types=["list"],
                type="list",
                output_type="list",
                default_value=DEFAULT_MULTI_SHOTS,
                tooltip="Shot sequence for Kling v3 multi-shot customize mode.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Widget(name="KlingMultiShotEditor", library="Griptape Nodes Library")},
                ui_options={"display_name": "shot sequence", "hide": True},
            )
        )
        with ParameterGroup(name="Multi-Shot Settings") as multi_shot_settings_group:
            ParameterInt(
                name="shot_count",
                default_value=1,
                tooltip="Number of shots (1-6) for customize shot type.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=[1, 2, 3, 4, 5, 6])},
                ui_options={"display_name": "shot count", "hide": True},
            )
        self.add_node_element(multi_shot_settings_group)

        for shot_index in range(1, MAX_MULTI_PROMPT_COUNT + 1):
            with ParameterGroup(name=f"Shot {shot_index}") as shot_group:
                ParameterString(
                    name=f"shot_{shot_index}_prompt",
                    tooltip=f"Prompt for shot {shot_index}",
                    allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                    multiline=True,
                    placeholder_text=f"Describe shot {shot_index}...",
                    ui_options={"display_name": f"shot {shot_index} prompt", "hide": True},
                )
                ParameterString(
                    name=f"shot_{shot_index}_duration",
                    default_value="1",
                    tooltip=f"Duration for shot {shot_index} as number-as-string.",
                    allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                    ui_options={"display_name": f"shot {shot_index} duration", "hide": True},
                )
            self.add_node_element(shot_group)

        self.add_parameter(
            ParameterString(
                name="negative_prompt",
                default_value="",
                tooltip="Negative text prompt (max 2500 chars)",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"multiline": True},
            )
        )

        # Image Inputs
        self.add_parameter(
            ParameterImage(
                name="image",
                default_value=None,
                tooltip="Start frame image (required). Accepts ImageArtifact, ImageUrlArtifact, URL, or Base64.",
                allowed_modes={ParameterMode.INPUT},
                hide_property=True,
                ui_options={"display_name": "Start Frame"},
                pre_run_validators=START_FRAME_LIMITS,
            )
        )
        self.add_parameter(
            ParameterImage(
                name="image_tail",
                default_value=None,
                tooltip="End frame image (optional). Kling v3 and earlier require pro mode. See model capabilities for per-model support.",
                allowed_modes={ParameterMode.INPUT},
                hide_property=True,
                ui_options={"display_name": "End Frame"},
                pre_run_validators=END_FRAME_LIMITS,
            )
        )
        self.add_parameter(
            ParameterList(
                name="middle_frames",
                item_converters=[
                    functools.partial(
                        normalize_artifact_input, artifact_type=ImageUrlArtifact, accepted_types=(ImageArtifact,)
                    )
                ],
                input_types=[
                    "ImageArtifact",
                    "ImageUrlArtifact",
                    "str",
                    "list[ImageArtifact]",
                    "list[ImageUrlArtifact]",
                    "list[str]",
                ],
                default_value=[],
                tooltip=(
                    "Keyframes between the start and end frame, in the order they appear (Kling 4.0 only). "
                    "Referenced in the prompt as @frame_2, @frame_3 and so on; the start frame is @frame_1."
                ),
                allowed_modes={ParameterMode.INPUT},
                ui_options={"expander": True, "display_name": "Middle Frames", "hide_property": True, "hide": True},
            )
        )

        # Generation Settings Group
        with ParameterGroup(name="Generation Settings") as gen_settings_group:
            ParameterFloat(
                name="cfg_scale",
                default_value=0.5,
                tooltip="Flexibility (0-1). Higher value = lower flexibility, stronger prompt relevance.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            )
            ParameterString(
                name="mode",
                default_value=DEFAULT_MODE,
                tooltip="Video generation mode. Supported modes vary by model; Kling v3.0 also supports 4k.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=V3_MODE_CHOICES)},
            )
            ParameterInt(
                name="duration",
                default_value=5,
                tooltip="Video length in seconds. Range varies by model.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=list(range(3, 16)))},
            )
            ParameterString(
                name="sound",
                default_value="off",
                tooltip="Generate native audio with the video (kling-v2-6 only)",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=["on", "off"])},
                ui_options={"hide": True},
            )
            ParameterString(
                name="resolution",
                default_value=kling_4.RESOLUTION_1080P,
                tooltip="Output resolution (Kling 4.0 and 4.5). Kling 4.0 Flash is 720p only. 480p on Kling 4.5 is a cheaper render.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={
                    Options(
                        choices=[
                            kling_4.RESOLUTION_480P,
                            kling_4.RESOLUTION_720P,
                            kling_4.RESOLUTION_1080P,
                            kling_4.RESOLUTION_4K,
                        ]
                    )
                },
                ui_options={"hide": True},
            )

            ParameterString(
                name="dynamic_range",
                default_value=kling_4.DYNAMIC_RANGE_SDR,
                tooltip="Dynamic range (Kling 4.0 at 1080p and 4k). HDR renders 10-bit HDR video for an extra per-second fee.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=kling_4.DYNAMIC_RANGES)},
                ui_options={"hide": True},
            )
        self.add_node_element(gen_settings_group)

        # Masks Group
        with ParameterGroup(name="Masks") as masks_group:
            ParameterImage(
                name="static_mask",
                default_value=None,
                tooltip="Static brush application area. Accepts ImageArtifact, ImageUrlArtifact, URL, or Base64.",
                allowed_modes={ParameterMode.INPUT},
                hide_property=True,
                pre_run_validators=STATIC_MASK_LIMITS,
            )
            ParameterString(
                name="dynamic_masks",
                default_value="",
                tooltip="JSON string for dynamic brush configuration list. Masks within JSON must be URL/Base64.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"multiline": True, "placeholder_text": "Enter JSON for dynamic masks..."},
            )
        masks_group.ui_options = {"hide": True}
        self.add_node_element(masks_group)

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

        self.add_parameter(
            ParameterString(
                name="kling_video_id",
                tooltip="The Kling AI video ID",
                allowed_modes={ParameterMode.OUTPUT},
                placeholder_text="The Kling AI video ID",
            )
        )

        self._output_file = ProjectFileParameter(
            node=self,
            name="output_file",
            default_filename="kling_image_video.mp4",
        )
        self._output_file.add_parameter()

        # Create status parameters for success/failure tracking
        self._create_status_parameters(
            result_details_tooltip="Details about the video generation result or any errors",
            result_details_placeholder="Generation status and details will appear here.",
            parameter_group_initially_collapsed=True,
        )

        # Set initial parameter visibility based on default model
        self._update_parameter_visibility_for_model(self.get_parameter_value("model_name") or "kling-v3")
        self._update_multi_shot_parameter_visibility()

        self.set_initial_node_size(height=1145)

    def _repair_replayed_model_dropdown(self, value: Any) -> Any:
        """Replace restored dropdown choices and rows with the current model list."""
        parameter = self.get_parameter_by_name("model_name")
        if parameter is None or self._model_access is None:
            return value
        options = parameter.find_elements_by_type(Options)
        if options and (
            options[0].choices != [*self._model_access.model_choices, *self.LEGACY_MODEL_VALUES]
            or [row["name"] for row in parameter.ui_options.get("data", [])] != self._model_access.model_choices
        ):
            # Reinstalling without removing the old trait leaves its converter active.
            parameter.remove_trait(options[0])
            self._model_access.reinstall_options()
        return value

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        """Handle parameter value changes to show/hide dependent parameters."""
        super().after_value_set(parameter, value)

        if parameter.name == "resolution":
            kling_4.sync_dynamic_range(self, str(self.get_parameter_value("model_name")))

        if parameter.name == "model_name":
            self._update_parameter_visibility_for_model(value)
            self._update_multi_shot_parameter_visibility()
            self._update_duration_choices()
        elif parameter.name in {"multi_shot", "shot_type", "shot_count"}:
            self._update_multi_shot_parameter_visibility()
        elif parameter.name == "mode":
            self._update_mode_dependent_features()
        elif parameter.name in {"image_tail", "middle_frames"}:
            model_id = self.get_parameter_value("model_name") or ""
            # Clearing a value the model can't use hides its input again.
            if kling_4.is_kling_4(model_id):
                self._apply_kling_4_visibility(model_id)
            elif parameter.name == "middle_frames":
                self._apply_kling_4_only_input_visibility()

    def _update_duration_choices(self) -> None:
        """Update duration dropdown based on the current model."""
        model_name = self.get_parameter_value("model_name") or "kling-v3"
        model_id = model_name
        capabilities = self.MODEL_CAPABILITIES.get(model_id, {})
        new_durations = list(capabilities.get("durations", [5, 10]))
        current_duration = self.get_parameter_value("duration")
        if current_duration in new_durations:
            self._update_option_choices("duration", new_durations, current_duration)  # type: ignore[arg-type]
        else:
            self._update_option_choices("duration", new_durations, new_durations[0])  # type: ignore[arg-type]

    def _update_parameter_visibility_for_model(self, model_name: str) -> None:
        """Update parameter visibility based on selected model."""
        model_id = model_name
        capabilities = self.MODEL_CAPABILITIES.get(model_id, {})

        if kling_4.is_kling_4(model_id):
            self._apply_kling_4_visibility(model_id)
            return

        self.hide_parameter_by_name("resolution")
        kling_4.sync_dynamic_range(self, model_id)
        self._apply_kling_4_only_input_visibility()
        self.show_parameter_by_name(["cfg_scale", "negative_prompt"])

        # Show mask features for all models
        self.show_parameter_by_name(["static_mask", "dynamic_masks"])

        # Show/hide image_tail (end frame) based on model support
        if capabilities.get("supports_tail_frame", False):
            self.show_parameter_by_name("image_tail")
        else:
            self.hide_parameter_by_name("image_tail")

        self._apply_generation_settings_visibility(model_id)

        if model_id == V3_MODEL_ID:
            self.show_parameter_by_name("multi_shot")
        else:
            self._hide_multi_shot_inputs()
            self.show_parameter_by_name("prompt")

    def _apply_kling_4_only_input_visibility(self) -> None:
        """On v1-v3, Middle Frames stays visible while it holds a value, so the validation
        error that blocks the run points at something the user can clear.
        """
        if self._middle_frame_inputs():
            self.show_parameter_by_name("middle_frames")
        else:
            self.hide_parameter_by_name("middle_frames")

    def _apply_kling_4_visibility(self, model_id: str) -> None:
        """Kling 4 models take frames and a resolution; they have no mode, cfg scale, masks or negative prompt.

        A keyframe input the selected model can't use stays visible while it holds a
        value, so the validation error that blocks the run points at something the
        user can clear.
        """
        capabilities = kling_4.KLING_4_CAPABILITIES[model_id]
        self.hide_parameter_by_name(["mode", "cfg_scale", "negative_prompt", "sound", "static_mask", "dynamic_masks"])
        self._hide_multi_shot_inputs()
        self.show_parameter_by_name(["prompt", "duration"])
        for name, supported, populated in (
            ("image_tail", capabilities.supports_end_frame, bool(self.get_parameter_value("image_tail"))),
            ("middle_frames", capabilities.supports_middle_frames, bool(self._middle_frame_inputs())),
        ):
            if supported or populated:
                self.show_parameter_by_name(name)
            else:
                self.hide_parameter_by_name(name)
        current = self.get_parameter_value("resolution")
        self._update_option_choices(
            "resolution", capabilities.resolutions, kling_4.resolution_choice(model_id, current)
        )
        self.show_parameter_by_name("resolution")
        kling_4.sync_dynamic_range(self, model_id)

    def _apply_generation_settings_visibility(self, model_id: str) -> None:
        """Apply mode/duration/sound visibility for selected model."""
        capabilities = self.MODEL_CAPABILITIES.get(model_id, {})
        modes = capabilities.get("modes", BASE_MODE_CHOICES)

        self.show_parameter_by_name("duration")

        if not modes:
            # No mode selection for this model — hide selector, keep value as pro
            self.hide_parameter_by_name("mode")
            if self.get_parameter_value("mode") != MODE_PRO:
                self.set_parameter_value("mode", MODE_PRO)
        else:
            self.show_parameter_by_name("mode")
            self._update_mode_choices(modes)

        if capabilities.get("supports_sound", False):
            self._update_mode_dependent_features()
        else:
            self.hide_parameter_by_name("sound")

    def _update_mode_choices(self, supported_modes: list[str]) -> None:
        """Keep the mode dropdown aligned with the selected model."""
        current_mode = self.get_parameter_value("mode")
        next_mode = current_mode if current_mode in supported_modes else DEFAULT_MODE
        if next_mode not in supported_modes:
            next_mode = supported_modes[0]

        self._update_option_choices("mode", supported_modes, next_mode)

    def _update_mode_dependent_features(self) -> None:
        """Show/hide features that depend on the current mode (e.g. sound for kling-v2-6)."""
        model_name = self.get_parameter_value("model_name") or ""
        model_id = model_name
        if model_id == "kling-v2-6":
            mode = self.get_parameter_value("mode") or MODE_PRO
            if mode == MODE_PRO:
                self.show_parameter_by_name("sound")
            else:
                self.hide_parameter_by_name("sound")
                if self.get_parameter_value("sound") != "off":
                    self.set_parameter_value("sound", "off")

    def _hide_multi_shot_inputs(self) -> None:
        """Hide multi-shot-specific UI inputs."""
        self.hide_parameter_by_name("multi_shot")
        self.hide_parameter_by_name("shot_type")
        self.hide_parameter_by_name("shot_count")
        self.hide_parameter_by_name("shots")
        for shot_index in range(1, MAX_MULTI_PROMPT_COUNT + 1):
            self.hide_parameter_by_name([f"shot_{shot_index}_prompt", f"shot_{shot_index}_duration"])

    def _update_multi_shot_parameter_visibility(self) -> None:
        """Toggle prompt and shot inputs for v3 multi-shot configurations."""
        model_name = self.get_parameter_value("model_name") or "kling-v3"
        model_id = model_name
        if model_id != V3_MODEL_ID:
            return

        is_multi_shot = bool(self.get_parameter_value("multi_shot"))
        shot_type = self.get_parameter_value("shot_type") or "customize"

        if not is_multi_shot:
            self.hide_parameter_by_name("shot_type")
            self.hide_parameter_by_name("shot_count")
            self.hide_parameter_by_name("shots")
            self.show_parameter_by_name("duration")
            self.show_parameter_by_name("prompt")
            for shot_index in range(1, MAX_MULTI_PROMPT_COUNT + 1):
                self.hide_parameter_by_name([f"shot_{shot_index}_prompt", f"shot_{shot_index}_duration"])
            return

        self.show_parameter_by_name("shot_type")
        if shot_type == "intelligence":
            self.show_parameter_by_name("prompt")
            self.hide_parameter_by_name("shot_count")
            self.hide_parameter_by_name("shots")
            self.show_parameter_by_name("duration")
            for shot_index in range(1, MAX_MULTI_PROMPT_COUNT + 1):
                self.hide_parameter_by_name([f"shot_{shot_index}_prompt", f"shot_{shot_index}_duration"])
            return

        # customize
        self.hide_parameter_by_name("prompt")
        self.hide_parameter_by_name("shot_count")
        self.show_parameter_by_name("shots")
        self.hide_parameter_by_name("duration")
        for shot_index in range(1, MAX_MULTI_PROMPT_COUNT + 1):
            self.hide_parameter_by_name([f"shot_{shot_index}_prompt", f"shot_{shot_index}_duration"])

    def _get_multi_shot_items_from_widget(self) -> list[dict[str, Any]]:
        """Extract and normalize multi-shot items from the widget-backed shots parameter."""
        raw_shots = self.get_parameter_value("shots")
        if not isinstance(raw_shots, list):
            return []

        normalized: list[dict[str, Any]] = []
        for index, raw_shot in enumerate(raw_shots, start=1):
            if not isinstance(raw_shot, dict):
                continue

            prompt_value = raw_shot.get("description", raw_shot.get("prompt", ""))
            prompt = str(prompt_value or "").strip()
            duration = str(raw_shot.get("duration", "") or "").strip()

            normalized.append({"index": index, "prompt": prompt, "duration": duration})

        return normalized

    async def aprocess(self) -> None:
        await super().aprocess()

    def _elide_base64_in_payload(self, payload: dict[str, Any]) -> str:
        """Override base implementation to handle raw base64 strings (not just data URIs).

        Kling API expects raw base64 strings without the data URI prefix, so we need
        custom logic to detect and elide them in logs.
        """
        # Field names that are known to contain image data
        IMAGE_FIELDS = {"image", "image_tail", "static_mask", "url"}

        def elide_value(obj: Any, key: str | None = None) -> Any:
            if isinstance(obj, str):
                # Check for raw base64 strings in known image fields FIRST
                # Raw base64 strings are very long and only contain base64 chars
                if key in IMAGE_FIELDS and len(obj) > 1000:
                    logger.debug(f"Eliding large string in field '{key}' with length {len(obj)}")
                    return f"[base64 string, {len(obj)} chars]"

                # Check for data URIs (base class handles these but include for completeness)
                match = re.match(r"^(data:[^;]+;base64,)(.+)$", obj)
                if match:
                    prefix, b64_data = match.groups()
                    return f"{prefix}[{len(b64_data)} chars]"

                return obj
            elif isinstance(obj, dict):
                return {k: elide_value(v, k) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [elide_value(item, key) for item in obj]
            return obj

        logger.debug(f"_elide_base64_in_payload called, payload keys: {list(payload.keys())}")
        elided = elide_value(payload)
        result = json.dumps(elided, indent=2)
        logger.debug(f"_elide_base64_in_payload result length: {len(result)}")
        return result

    def _get_api_model_id(self) -> str:
        """Get the API model ID for this generation.

        Appends :image2video modality to the model name.
        """
        return f"{self._get_selected_model_id()}:image2video"

    async def _build_payload(self) -> dict[str, Any]:
        """Build the request payload for Kling API.

        Returns:
            dict: The request payload (model field excluded, handled by base class)
        """
        model_name = self.get_parameter_value("model_name") or "kling-v2-6"
        model_id = model_name
        if kling_4.is_kling_4(model_id):
            return await self._build_kling_4_payload(model_id)

        # Normalize image parameters before processing
        image_input = normalize_artifact_input(
            self.get_parameter_value("image"),
            ImageUrlArtifact,
            accepted_types=(ImageArtifact,),
        )
        image_tail_input = normalize_artifact_input(
            self.get_parameter_value("image_tail"),
            ImageUrlArtifact,
            accepted_types=(ImageArtifact,),
        )
        static_mask_input = normalize_artifact_input(
            self.get_parameter_value("static_mask"),
            ImageUrlArtifact,
            accepted_types=(ImageArtifact,),
        )

        image = await self._prepare_image_data_url_async(image_input)
        image_tail = await self._prepare_image_data_url_async(image_tail_input)
        prompt = self.get_parameter_value("prompt") or ""
        negative_prompt = self.get_parameter_value("negative_prompt") or ""
        cfg_scale = self.get_parameter_value("cfg_scale") or 0.5
        mode = self.get_parameter_value("mode") or DEFAULT_MODE
        duration = self.get_parameter_value("duration") or 5
        sound = self.get_parameter_value("sound") or "off"
        static_mask = await self._prepare_image_data_url_async(static_mask_input)
        dynamic_masks = self.get_parameter_value("dynamic_masks") or ""

        payload: dict[str, Any] = {
            "model_name": model_id,
            "duration": int(duration),
            "cfg_scale": float(cfg_scale),
            "mode": mode,
        }

        # Add images
        if image:
            payload["image"] = image

        if image_tail:
            payload["image_tail"] = image_tail

        self._add_prompt_fields(payload, model_id, prompt)

        if negative_prompt:
            payload["negative_prompt"] = negative_prompt.strip()

        # Add sound parameter for v2.6
        if model_id == "kling-v2-6" and sound:
            payload["sound"] = sound

        # Add masks if provided
        if static_mask:
            payload["static_mask"] = static_mask

        if dynamic_masks:
            with suppress(json.JSONDecodeError):
                payload["dynamic_masks"] = json.loads(dynamic_masks)

        return payload

    def _middle_frame_inputs(self) -> list[Any]:
        frames = self.get_parameter_value("middle_frames") or []
        if not isinstance(frames, list):
            frames = [frames]
        return [frame for frame in frames if frame]

    async def _build_kling_4_payload(self, model_id: str) -> dict[str, Any]:
        """Keyframes in playback order, ids frame_1..frame_n so the prompt can reference them."""
        capabilities = kling_4.KLING_4_CAPABILITIES[model_id]
        frame_inputs: list[tuple[str, str, Any]] = [("first_frame", "Start Frame", self.get_parameter_value("image"))]
        if capabilities.supports_middle_frames:
            frame_inputs += [("middle_frame", "Middle Frames", frame) for frame in self._middle_frame_inputs()]
        if capabilities.supports_end_frame and self.get_parameter_value("image_tail"):
            frame_inputs.append(("last_frame", "End Frame", self.get_parameter_value("image_tail")))

        contents: list[dict[str, Any]] = [
            {"type": "prompt", "text": (self.get_parameter_value("prompt") or "").strip()}
        ]
        # Ids follow input position; a frame that won't load raises rather than shifting them.
        for frame_number, (frame_type, label, frame_input) in enumerate(frame_inputs, start=1):
            image = await kling_4.prepare_image(
                normalize_artifact_input(frame_input, ImageUrlArtifact, accepted_types=(ImageArtifact,)),
                label=label,
                node_name=self.name,
            )
            contents.append(kling_4.image_item(frame_type, image, f"frame_{frame_number}"))

        return {
            "contents": contents,
            "settings": kling_4.build_settings(
                resolution=self.get_parameter_value("resolution") or capabilities.default_resolution,
                duration=int(self.get_parameter_value("duration") or 5),
                dynamic_range=self.get_parameter_value("dynamic_range"),
            ),
        }

    def _add_prompt_fields(self, payload: dict[str, Any], model_id: str, prompt: str) -> None:
        """Attach prompt or multi_prompt fields based on multi-shot mode."""
        multi_shot = bool(self.get_parameter_value("multi_shot"))
        shot_type = self.get_parameter_value("shot_type") or "customize"
        shot_count = self.get_parameter_value("shot_count") or 1
        if model_id == V3_MODEL_ID:
            payload["multi_shot"] = multi_shot
            if multi_shot:
                payload["shot_type"] = shot_type
                if shot_type == "customize":
                    payload["prompt"] = ""
                    payload["multi_prompt"] = self._build_customize_multi_prompt_payload(shot_count)
                    summed_duration = self._sum_multi_prompt_duration_seconds(payload["multi_prompt"])
                    if summed_duration is not None:
                        payload["duration"] = summed_duration
                elif prompt:
                    payload["prompt"] = prompt.strip()
            elif prompt:
                payload["prompt"] = prompt.strip()
            return

        if prompt:
            payload["prompt"] = prompt.strip()

    def _build_customize_multi_prompt_payload(self, shot_count: Any) -> list[dict[str, Any]]:
        """Build multi_prompt payload from shot input parameters."""
        widget_items = self._get_multi_shot_items_from_widget()
        if widget_items:
            return widget_items

        try:
            shot_count_int = int(shot_count)
        except (TypeError, ValueError):
            shot_count_int = 1
        shot_count_int = max(1, min(MAX_MULTI_PROMPT_COUNT, shot_count_int))

        return [
            {
                "index": shot_index,
                "prompt": (self.get_parameter_value(f"shot_{shot_index}_prompt") or "").strip(),
                "duration": str(self.get_parameter_value(f"shot_{shot_index}_duration") or "").strip(),
            }
            for shot_index in range(1, shot_count_int + 1)
        ]

    @staticmethod
    def _sum_multi_prompt_duration_seconds(multi_prompt: list[dict[str, Any]]) -> int | None:
        """Sum duration fields from multi_prompt items as integer seconds."""
        total_duration = Decimal(0)
        for shot in multi_prompt:
            try:
                shot_duration = Decimal(str(shot.get("duration", "") or ""))
            except InvalidOperation:
                return None

            if shot_duration < 1:
                return None
            total_duration += shot_duration

        if total_duration != total_duration.to_integral_value():
            return None

        return int(total_duration)

    def _validate_customize_multi_shot(  # noqa: C901, PLR0912, PLR0915
        self, exceptions: list[Exception], shot_count: Any, duration: Any
    ) -> None:
        """Validate customize multi-shot inputs."""
        widget_items = self._get_multi_shot_items_from_widget()
        if widget_items:
            if not (1 <= len(widget_items) <= MAX_MULTI_PROMPT_COUNT):
                exceptions.append(
                    ValueError(
                        f"Shots must contain between 1 and {MAX_MULTI_PROMPT_COUNT} items (got {len(widget_items)})."
                    )
                )

            total_duration = Decimal(0)
            for item in widget_items[:MAX_MULTI_PROMPT_COUNT]:
                shot_index = item["index"]
                component_prompt = item["prompt"]
                component_duration = item["duration"]

                if not component_prompt:
                    exceptions.append(ValueError(f"Shot {shot_index} prompt must be a non-empty string."))
                elif len(component_prompt) > MAX_PROMPT_LENGTH:
                    exceptions.append(
                        ValueError(
                            f"Shot {shot_index} prompt exceeds {MAX_PROMPT_LENGTH} characters "
                            f"(got: {len(component_prompt)} characters)."
                        )
                    )

                try:
                    component_duration_decimal = Decimal(component_duration)
                except InvalidOperation:
                    exceptions.append(
                        ValueError(
                            f"Shot {shot_index} has invalid duration '{component_duration}'. "
                            "Expected a number-as-string."
                        )
                    )
                    continue

                if component_duration_decimal < 1:
                    exceptions.append(
                        ValueError(f"Shot {shot_index} duration must be at least 1 (got {component_duration}).")
                    )
                if component_duration_decimal != component_duration_decimal.to_integral_value():
                    exceptions.append(
                        ValueError(
                            f"Shot {shot_index} duration must be an integer number of seconds "
                            f"(got {component_duration})."
                        )
                    )
                total_duration += component_duration_decimal

            if total_duration <= 0:
                exceptions.append(
                    ValueError(f"Multi-shot durations must sum to a value greater than 0 (got {total_duration}).")
                )
            return

        try:
            shot_count_int = int(shot_count)
        except (TypeError, ValueError):
            exceptions.append(ValueError(f"'shot count' must be an integer between 1 and {MAX_MULTI_PROMPT_COUNT}."))
            shot_count_int = 1

        if not (1 <= shot_count_int <= MAX_MULTI_PROMPT_COUNT):
            exceptions.append(
                ValueError(f"'shot count' must be between 1 and {MAX_MULTI_PROMPT_COUNT} (got {shot_count_int}).")
            )
        shot_count_int = max(1, min(MAX_MULTI_PROMPT_COUNT, shot_count_int))

        total_duration = Decimal(0)
        requested_duration = Decimal(str(duration))
        for shot_index in range(1, shot_count_int + 1):
            component_prompt = (self.get_parameter_value(f"shot_{shot_index}_prompt") or "").strip()
            component_duration = self.get_parameter_value(f"shot_{shot_index}_duration")

            if not component_prompt:
                exceptions.append(ValueError(f"Shot {shot_index} prompt must be a non-empty string."))
            elif len(component_prompt) > MAX_PROMPT_LENGTH:
                exceptions.append(
                    ValueError(
                        f"Shot {shot_index} prompt exceeds {MAX_PROMPT_LENGTH} characters "
                        f"(got: {len(component_prompt)} characters)."
                    )
                )

            if not isinstance(component_duration, str):
                exceptions.append(ValueError(f"Shot {shot_index} duration must be a string number."))
                continue

            try:
                component_duration_decimal = Decimal(component_duration)
            except InvalidOperation:
                exceptions.append(
                    ValueError(
                        f"Shot {shot_index} has invalid duration '{component_duration}'. Expected a number-as-string."
                    )
                )
                continue

            if component_duration_decimal < 1:
                exceptions.append(
                    ValueError(f"Shot {shot_index} duration must be at least 1 (got {component_duration}).")
                )
            if component_duration_decimal > requested_duration:
                exceptions.append(
                    ValueError(
                        f"Shot {shot_index} duration cannot exceed requested duration "
                        f"{duration} (got {component_duration})."
                    )
                )
            total_duration += component_duration_decimal

        if total_duration != requested_duration:
            exceptions.append(ValueError(f"Multi-shot durations must sum to {duration} (got {total_duration})."))

    async def _prepare_image_data_url_async(self, image_input: Any) -> str | None:
        """Load an image input as raw base64; Kling expects no ``data:`` prefix."""
        data_uri = await prepare_media_data_uri(image_input, kind="image", node_name=self.name)
        if not data_uri:
            return None
        return data_uri.split(";base64,", 1)[-1]

    async def _parse_result(self, result_json: dict[str, Any], generation_id: str) -> None:
        """Save the hosted video and record Kling's own id for it.

        Kling 4 models report the id in `data[].outputs[]`; v1-v3 in `data.task_result.videos[]`.
        """
        video_id = kling_4.kling_video_id(result_json)
        if video_id:
            self.parameter_output_values["kling_video_id"] = video_id
            logger.info("Video ID: %s", video_id)

        await self._save_generated_media(
            generation_id,
            "video_url",
            lambda v, n: VideoUrlArtifact(value=v, name=n),
            kind=ArtifactKind.VIDEO,
        )

    def _set_safe_defaults(self) -> None:
        """Clear output parameters on error."""
        self.parameter_output_values["video_url"] = None
        self.parameter_output_values["kling_video_id"] = ""

    def _validate_kling_4(self, exceptions: list[Exception], model_id: str) -> list[Exception]:
        capabilities = kling_4.KLING_4_CAPABILITIES[model_id]
        exceptions += kling_4.validate_common(
            model_id,
            prompt=self.get_parameter_value("prompt"),
            resolution=self.get_parameter_value("resolution"),
            duration=self.get_parameter_value("duration"),
            dynamic_range=self.get_parameter_value("dynamic_range"),
        )

        if not self.get_parameter_value("image"):
            exceptions.append(ValueError(f"{model_id} needs a start frame. Connect an image to 'Start Frame'."))

        middle_frames = self._middle_frame_inputs()
        if not capabilities.supports_end_frame and (middle_frames or self.get_parameter_value("image_tail")):
            exceptions.append(
                ValueError(
                    f"{model_id} supports a start frame only. Clear 'End Frame' and 'Middle Frames', "
                    "or select Kling 4.0 to use them."
                )
            )
        elif middle_frames and not capabilities.supports_middle_frames:
            exceptions.append(
                ValueError(
                    f"{model_id} does not take middle frames. Clear 'Middle Frames', or select Kling 4.0 to use them."
                )
            )
        frame_count = 1 + len(middle_frames) + (1 if self.get_parameter_value("image_tail") else 0)
        if capabilities.supports_middle_frames and frame_count > kling_4.MAX_IMAGES:
            exceptions.append(
                ValueError(f"Kling 4.0 accepts up to {kling_4.MAX_IMAGES} keyframes in total (got {frame_count}).")
            )

        return exceptions

    def validate_before_node_run(self) -> list[Exception] | None:  # noqa: C901, PLR0912
        """Validate parameters before execution."""
        exceptions = super().validate_before_node_run() or []

        # Get parameter values
        model_name = self.get_parameter_value("model_name") or "kling-v2-6"
        model_id = model_name
        image = self.get_parameter_value("image")
        image_tail = self.get_parameter_value("image_tail")
        prompt = self.get_parameter_value("prompt") or ""
        multi_shot = bool(self.get_parameter_value("multi_shot"))
        shot_type = self.get_parameter_value("shot_type") or "customize"
        shot_count = self.get_parameter_value("shot_count") or 1
        negative_prompt = self.get_parameter_value("negative_prompt") or ""
        cfg_scale = self.get_parameter_value("cfg_scale") or 0.5
        mode = self.get_parameter_value("mode") or "pro"
        duration = self.get_parameter_value("duration") or 5
        dynamic_masks = self.get_parameter_value("dynamic_masks") or ""

        if kling_4.is_kling_4(model_id):
            return self._validate_kling_4(exceptions, model_id) or None

        # The v1-v3 payload has no middle frames; running without them would drop them silently.
        if self._middle_frame_inputs():
            exceptions.append(
                ValueError(
                    f"{model_id} does not take middle frames. Clear 'Middle Frames', or select Kling 4.0 to use them."
                )
            )

        # Validate at least one image is provided
        if not image and not image_tail:
            exceptions.append(
                ValueError("A start or end frame is required. Connect an image to 'Start Frame' or 'End Frame'.")
            )

        # Validate prompt length
        requires_prompt = model_id != V3_MODEL_ID or (not multi_shot) or shot_type == "intelligence"
        if requires_prompt and not prompt.strip():
            exceptions.append(ValueError("A prompt is required to generate video. Enter one in 'prompt'."))

        if requires_prompt and len(prompt) > MAX_PROMPT_LENGTH:
            exceptions.append(
                ValueError(f"'prompt' exceeds {MAX_PROMPT_LENGTH} characters (got: {len(prompt)} characters).")
            )

        if model_id == V3_MODEL_ID and multi_shot:
            if shot_type not in {"customize", "intelligence"}:
                exceptions.append(ValueError("'shot type' must be 'customize' or 'intelligence'."))

            if shot_type == "customize":
                self._validate_customize_multi_shot(exceptions, shot_count, duration)

        # Validate negative prompt length
        if negative_prompt and len(negative_prompt) > MAX_PROMPT_LENGTH:
            exceptions.append(
                ValueError(
                    f"'negative_prompt' exceeds {MAX_PROMPT_LENGTH} characters (got: {len(negative_prompt)} characters)."
                )
            )

        # Validate cfg_scale
        if not (0 <= cfg_scale <= 1):
            exceptions.append(ValueError("'cfg_scale' must be between 0.0 and 1.0."))

        # Validate model-specific constraints
        capabilities = self.MODEL_CAPABILITIES.get(model_id, {})
        model_modes = capabilities.get("modes", BASE_MODE_CHOICES)

        # Skip mode validation for no-mode models (modes: []) — mode is always pro internally
        if model_modes and mode not in model_modes:
            exceptions.append(
                ValueError(f"Model {model_name} does not support mode '{mode}'. Valid modes: {', '.join(model_modes)}")
            )

        is_v3_customize_multi_shot = model_id == V3_MODEL_ID and multi_shot and shot_type == "customize"
        if (not is_v3_customize_multi_shot) and duration not in capabilities.get("durations", [5, 10]):
            valid_durations = capabilities.get("durations", [])
            exceptions.append(
                ValueError(
                    f"Model {model_name} does not support duration {duration}s. "
                    f"Valid durations: {', '.join(map(str, valid_durations))}"
                )
            )

        # Validate tail frame support
        if image_tail:
            supports_tail = capabilities.get("supports_tail_frame", False)
            if not supports_tail:
                exceptions.append(ValueError(f"Model {model_name} does not support 'End Frame'."))

            if supports_tail and mode != "pro":
                exceptions.append(ValueError("'End Frame' requires pro mode."))

        # Validate dynamic_masks JSON if provided
        if dynamic_masks:
            try:
                json.loads(dynamic_masks)
            except json.JSONDecodeError as e:
                exceptions.append(ValueError(f"'dynamic_masks' is not valid JSON: {e}"))

        return exceptions if exceptions else None

    def input_limits_url(self) -> str | None:
        return INPUT_LIMITS_URL
