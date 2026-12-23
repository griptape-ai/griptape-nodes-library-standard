from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from typing import Any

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
from griptape_nodes.traits.options import Options
from griptape_nodes.utils.artifact_normalization import normalize_artifact_input, normalize_artifact_list

from griptape_nodes_library.media import MediaKind, prepare_media_data_uri
from griptape_nodes_library.media.public_urls import (
    PublicListItemUrl,
    adelete_uploaded_artifacts,
    gather_limited,
    public_list_item_helpers,
)
from griptape_nodes_library.proxy import ArtifactKind, GriptapeProxyNode

logger = logging.getLogger("griptape_nodes")

__all__ = ["MinimaxH3VideoGeneration"]

H3_MODEL_ID = "MiniMax-H3"
H3_HIGHSPEED_MODEL_ID = "MiniMax-H3-Highspeed"
H3_LITE_MODEL_ID = "MiniMax-H3-Lite"

PROMPT_MAX_LENGTH = 7_000

MAX_REFERENCE_IMAGES = 9
MAX_REFERENCE_VIDEOS = 3
MAX_REFERENCE_AUDIO = 3
MAX_REFERENCES = 12

DEFAULT_RESOLUTION = "768P"

RATIO_ADAPTIVE = "adaptive"
RATIO_CHOICES = ("16:9", "9:16", "1:1", "4:3", "3:4", "21:9")
DEFAULT_RATIO = "16:9"

MIN_DURATION = 4
MAX_DURATION = 15
DURATION_CHOICES = tuple(range(MIN_DURATION, MAX_DURATION + 1))
DEFAULT_DURATION = 5

# MiniMax refuses a larger request body, and images and audio are sent inside it.
MAX_INLINE_MEDIA_BYTES = 64 * 1024 * 1024

FRAME_PARAMETERS = ("first_frame", "last_frame")
REFERENCE_IMAGES_PARAMETER = "reference_images"
REFERENCE_VIDEOS_PARAMETER = "reference_videos"
REFERENCE_AUDIO_PARAMETER = "reference_audio"
REFERENCE_PARAMETERS = (REFERENCE_IMAGES_PARAMETER, REFERENCE_VIDEOS_PARAMETER, REFERENCE_AUDIO_PARAMETER)

VIDEO_UPLOAD_DISCLAIMER = "The MiniMax service utilizes this URL to access the reference video."


class GenerationMode(StrEnum):
    """Which of the node's inputs a run uses."""

    TEXT = "Text to Video"
    FRAMES = "First/Last Frame"
    REFERENCES = "References"


@dataclass(frozen=True)
class H3ModelCapabilities:
    """What one H3 model accepts.

    Args:
        display_name: The model's name in error messages.
        resolutions: The ``resolution`` values the model accepts.
        supports_adaptive_ratio: Whether References mode can leave the ratio to the model.
    """

    display_name: str
    resolutions: tuple[str, ...]
    supports_adaptive_ratio: bool


MODEL_CAPABILITIES: dict[str, H3ModelCapabilities] = {
    H3_MODEL_ID: H3ModelCapabilities(
        display_name="MiniMax H3", resolutions=("768P", "2K"), supports_adaptive_ratio=True
    ),
    H3_HIGHSPEED_MODEL_ID: H3ModelCapabilities(
        display_name="MiniMax H3 Highspeed", resolutions=("480P", "768P"), supports_adaptive_ratio=True
    ),
    H3_LITE_MODEL_ID: H3ModelCapabilities(
        display_name="MiniMax H3 Lite", resolutions=("480P", "768P"), supports_adaptive_ratio=False
    ),
}


def _ratio_choices(mode: str, capabilities: H3ModelCapabilities) -> list[str]:
    """The ratios ``mode`` accepts. First/Last Frame has none: the output follows the frame."""
    if mode == GenerationMode.REFERENCES and capabilities.supports_adaptive_ratio:
        return [RATIO_ADAPTIVE, *RATIO_CHOICES]
    return list(RATIO_CHOICES)


class MinimaxH3VideoGeneration(GriptapeProxyNode):
    """Generate a video with MiniMax H3, H3 Highspeed or H3 Lite via the Griptape Cloud model proxy.

    ``mode`` picks which inputs are used. Inputs of the other modes are hidden, and ignored if set.

    Documentation: https://platform.minimax.io/docs/api-reference/video-generation-v2-create

    Inputs:
        - model (str): H3 model to use (default: MiniMax-H3)
        - mode (str): Text to Video, First/Last Frame, or References
        - prompt (str): Text description (required, max 7,000 characters)
        - first_frame / last_frame (ImageUrlArtifact): Frame images; at least one in First/Last Frame mode
        - reference_images (list): Up to 9 reference images
        - reference_videos (list): Up to 3 reference videos (15s combined)
        - reference_audio (list): Up to 3 reference audio clips (15s combined)
        - resolution (str): 768P or 2K for H3; 480P or 768P for Highspeed and Lite
        - ratio (str): Output aspect ratio; not used in First/Last Frame mode
        - duration (int): Video duration in seconds (4-15)
        - generate_audio (bool): Generate audio with the video (default: True)

    Outputs:
        - generation_id (str): Griptape Cloud generation id
        - provider_response (dict): Verbatim response from the model proxy
        - video (VideoUrlArtifact): Generated video as URL artifact
        - was_successful (bool): Whether the generation succeeded
        - result_details (str): Details about the generation result or any errors
    """

    # 30 minutes at the default interval: a long 2K render can take over 20.
    DEFAULT_MAX_ATTEMPTS = 360

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.category = "API Nodes"
        self.description = "Generate video via MiniMax H3 through Griptape Cloud model proxy"

        model_param = ParameterString(
            name="model",
            default_value=H3_MODEL_ID,
            tooltip=(
                "MiniMax H3 has the highest quality and renders up to 2K. Highspeed balances quality and speed, "
                "and Lite is the lightest."
            ),
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            ui_options={"display_name": "Model"},
        )
        self.add_parameter(model_param)
        # License-policy dropdown: the component adds Options + refresh Button traits and
        # marks the models the license denies; the proxy base refuses a denied selection.
        self._model_access = ModelAccessComponent(
            node=self,
            parameter=model_param,
            model_choices=list(MODEL_CAPABILITIES),
            default_model=H3_MODEL_ID,
            keep_unlisted_values=True,
        )

        self.add_parameter(
            ParameterString(
                name="mode",
                default_value=GenerationMode.TEXT.value,
                tooltip=(
                    "Text to Video uses only the prompt. First/Last Frame animates from or to an image. "
                    "References guides the video with images, videos and audio."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"display_name": "Mode"},
                traits={Options(choices=[mode.value for mode in GenerationMode], keep_unlisted=True)},
            )
        )

        self.add_parameter(
            ParameterString(
                name="prompt",
                default_value="",
                tooltip=f"Text description of the video. Required, max {PROMPT_MAX_LENGTH:,} characters.",
                multiline=True,
                placeholder_text="Describe the video...",
                allow_output=False,
                ui_options={"display_name": "Prompt"},
            )
        )

        self.add_parameter(
            ParameterImage(
                name="first_frame",
                default_value=None,
                tooltip="Image the video starts on.",
                allowed_modes={ParameterMode.INPUT},
                hide_property=True,
                ui_options={"display_name": "First Frame"},
            )
        )
        self.add_parameter(
            ParameterImage(
                name="last_frame",
                default_value=None,
                tooltip="Image the video ends on.",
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
                tooltip=f"Reference images (up to {MAX_REFERENCE_IMAGES}).",
                allowed_modes={ParameterMode.INPUT},
                ui_options={"display_name": "Reference Images", "expander": True, "hide_property": True},
                child_prefix="Reference Image",
                max_items=MAX_REFERENCE_IMAGES,
            )
        )
        reference_videos = ParameterList(
            name=REFERENCE_VIDEOS_PARAMETER,
            input_types=["VideoUrlArtifact", "str"],
            type="VideoUrlArtifact",
            default_value=[],
            tooltip=f"Reference videos (up to {MAX_REFERENCE_VIDEOS}, 2-15s each and 15s combined).",
            allowed_modes={ParameterMode.INPUT},
            ui_options={"display_name": "Reference Videos", "expander": True, "hide_property": True},
            child_prefix="Reference Video",
            max_items=MAX_REFERENCE_VIDEOS,
        )
        self.add_parameter(reference_videos)
        reference_videos.set_badge(
            variant="cloud-upload",
            title="Media Upload",
            message=(
                f"The {self.name} node requires public URLs for the parameter: {REFERENCE_VIDEOS_PARAMETER}.\n\n"
                f"{VIDEO_UPLOAD_DISCLAIMER}\n"
                "Executing this node will generate short lived, public URLs for the videos, which will be "
                "cleaned up after execution.\n"
            ),
            hide_clear_button=False,
        )
        self._reference_video_helpers: list[PublicListItemUrl] = []
        self.add_parameter(
            ParameterList(
                name=REFERENCE_AUDIO_PARAMETER,
                item_converters=[
                    partial(normalize_artifact_input, artifact_type=AudioUrlArtifact, accepted_types=(AudioArtifact,))
                ],
                input_types=["AudioArtifact", "AudioUrlArtifact", "str"],
                default_value=[],
                tooltip=f"Reference audio (up to {MAX_REFERENCE_AUDIO} clips, 2-15s each and 15s combined).",
                allowed_modes={ParameterMode.INPUT},
                ui_options={"display_name": "Reference Audio", "expander": True, "hide_property": True},
                child_prefix="Reference Audio",
                max_items=MAX_REFERENCE_AUDIO,
            )
        )

        with ParameterGroup(name="Generation Settings") as settings_group:
            ParameterString(
                name="resolution",
                default_value=DEFAULT_RESOLUTION,
                tooltip="Output resolution. 2K is MiniMax H3 only; 480P is Highspeed and Lite only.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=list(MODEL_CAPABILITIES[H3_MODEL_ID].resolutions), keep_unlisted=True)},
            )

            ParameterString(
                name="ratio",
                default_value=DEFAULT_RATIO,
                tooltip=(
                    "Output aspect ratio. In References mode, adaptive lets MiniMax H3 and Highspeed choose it "
                    "from the references."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=list(RATIO_CHOICES), keep_unlisted=True)},
            )

            ParameterInt(
                name="duration",
                default_value=DEFAULT_DURATION,
                tooltip=f"Video duration in seconds ({MIN_DURATION}-{MAX_DURATION}).",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=list(DURATION_CHOICES), keep_unlisted=True)},
            )

            ParameterBool(
                name="generate_audio",
                default_value=True,
                tooltip="Generate audio with the video.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"display_name": "Generate Audio"},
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

        self._output_file = ProjectFileParameter(
            node=self,
            name="output_file",
            default_filename="minimax_h3_video.mp4",
        )
        self._output_file.add_parameter()

        self._create_status_parameters(
            result_details_tooltip="Details about the video generation result or any errors",
            result_details_placeholder="Generation status and details will appear here.",
            parameter_group_initially_collapsed=True,
        )

        self._update_parameter_visibility()

    def _restrict_option_choices(self, parameter_name: str, choices: list[Any], *, fallback: Any) -> None:
        """Narrow a parameter's Options to the accepted values, resetting an invalid current value.

        A value from a connection is left for _validate_parameters to report, so a run never uses a
        setting other than the one connected.
        """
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
        if current_value not in choices and not self._param_has_incoming_connection(parameter_name):
            logger.warning(
                "%s: %r is not available with the current settings, so %s was reset to %r.",
                self.name,
                current_value,
                parameter_name,
                fallback,
            )
            self.set_parameter_value(parameter_name, fallback)

    def _update_parameter_visibility(self) -> None:
        """Show the inputs the selected mode uses, and offer the settings the model accepts."""
        # An unknown model or mode can arrive over a connection. The dropdowns keep the defaults'
        # choices for it, and _validate_parameters reports it.
        capabilities = MODEL_CAPABILITIES.get(self._get_api_model_id(), MODEL_CAPABILITIES[H3_MODEL_ID])
        mode = self.get_parameter_value("mode")

        self._restrict_option_choices("resolution", list(capabilities.resolutions), fallback=DEFAULT_RESOLUTION)
        self._restrict_option_choices("ratio", _ratio_choices(mode, capabilities), fallback=DEFAULT_RATIO)

        for names, shown in (
            (FRAME_PARAMETERS, mode == GenerationMode.FRAMES),
            (REFERENCE_PARAMETERS, mode == GenerationMode.REFERENCES),
            (("ratio",), mode != GenerationMode.FRAMES),
        ):
            if shown:
                self.show_parameter_by_name(list(names))
            else:
                self.hide_parameter_by_name(list(names))

    def after_value_set(self, parameter: Any, value: Any) -> None:
        if parameter.name in FRAME_PARAMETERS:
            artifact = normalize_artifact_input(value, ImageUrlArtifact, accepted_types=(ImageArtifact,))
            if artifact != value:
                self.set_parameter_value(parameter.name, artifact)

        if parameter.name in {"model", "mode"}:
            self._update_parameter_visibility()

        return super().after_value_set(parameter, value)

    def validate_before_node_run(self) -> list[Exception] | None:
        exceptions = super().validate_before_node_run() or []
        try:
            self._validate_parameters(self._get_parameters())
        except ValueError as e:
            exceptions.append(e)
        return exceptions if exceptions else None

    def _get_parameters(self) -> dict[str, Any]:
        def frame(name: str) -> Any:
            return normalize_artifact_input(
                self.get_parameter_value(name), ImageUrlArtifact, accepted_types=(ImageArtifact,)
            )

        reference_images = [value for value in self.get_parameter_value(REFERENCE_IMAGES_PARAMETER) or [] if value]
        reference_audio = [value for value in self.get_parameter_value(REFERENCE_AUDIO_PARAMETER) or [] if value]

        return {
            "model": self._get_api_model_id(),
            "mode": self.get_parameter_value("mode"),
            "prompt": self.get_parameter_value("prompt") or "",
            "first_frame": frame("first_frame"),
            "last_frame": frame("last_frame"),
            REFERENCE_IMAGES_PARAMETER: normalize_artifact_list(
                reference_images, ImageUrlArtifact, accepted_types=(ImageArtifact,)
            ),
            REFERENCE_VIDEOS_PARAMETER: [
                value for value in self.get_parameter_value(REFERENCE_VIDEOS_PARAMETER) or [] if value
            ],
            REFERENCE_AUDIO_PARAMETER: normalize_artifact_list(
                reference_audio, AudioUrlArtifact, accepted_types=(AudioArtifact,)
            ),
            "resolution": self.get_parameter_value("resolution"),
            "ratio": self.get_parameter_value("ratio"),
            "duration": self.get_parameter_value("duration"),
            "generate_audio": self.get_parameter_value("generate_audio"),
        }

    def _validate_parameters(self, params: dict[str, Any]) -> None:
        """Raise ValueError for settings MiniMax would refuse.

        The dropdowns only offer accepted values, but any of them can arrive over a connection.
        """
        capabilities = MODEL_CAPABILITIES.get(params["model"])
        if capabilities is None:
            msg = f"Unknown model {params['model']!r}. Supported models: {', '.join(MODEL_CAPABILITIES)}."
            raise ValueError(msg)

        mode = params["mode"]
        if mode not in list(GenerationMode):
            msg = f"Unknown mode {mode!r}. Supported modes: {', '.join(GenerationMode)}."
            raise ValueError(msg)

        prompt = params["prompt"]
        if not prompt.strip():
            msg = "'Prompt' is empty. MiniMax H3 needs a prompt in every mode."
            raise ValueError(msg)
        if len(prompt) > PROMPT_MAX_LENGTH:
            msg = f"'Prompt' is {len(prompt):,} characters, which is over the {PROMPT_MAX_LENGTH:,} character limit."
            raise ValueError(msg)

        if mode == GenerationMode.FRAMES and not any(params[name] for name in FRAME_PARAMETERS):
            msg = f"{GenerationMode.FRAMES} mode needs an image. Connect 'First Frame', 'Last Frame' or both."
            raise ValueError(msg)
        if mode == GenerationMode.REFERENCES:
            self._validate_references(params)

        if params["resolution"] not in capabilities.resolutions:
            accepted = " or ".join(capabilities.resolutions)
            msg = f"{capabilities.display_name} supports resolution {accepted}, got {params['resolution']!r}."
            raise ValueError(msg)

        ratios = _ratio_choices(mode, capabilities)
        if mode != GenerationMode.FRAMES and params["ratio"] not in ratios:
            msg = (
                f"{capabilities.display_name} supports ratio {', '.join(ratios)} in {mode} mode, "
                f"got {params['ratio']!r}."
            )
            raise ValueError(msg)

        if params["duration"] not in DURATION_CHOICES:
            msg = f"'Duration' must be {MIN_DURATION} to {MAX_DURATION} seconds, got {params['duration']}."
            raise ValueError(msg)

    def _validate_references(self, params: dict[str, Any]) -> None:
        counts = {
            "reference images": (len(params[REFERENCE_IMAGES_PARAMETER]), MAX_REFERENCE_IMAGES),
            "reference videos": (len(params[REFERENCE_VIDEOS_PARAMETER]), MAX_REFERENCE_VIDEOS),
            "reference audio clips": (len(params[REFERENCE_AUDIO_PARAMETER]), MAX_REFERENCE_AUDIO),
        }
        total = sum(count for count, _ in counts.values())
        if not total:
            msg = f"{GenerationMode.REFERENCES} mode needs at least one reference image, video or audio clip."
            raise ValueError(msg)
        for label, (count, limit) in counts.items():
            if count > limit:
                msg = f"MiniMax H3 supports up to {limit} {label}, got {count}."
                raise ValueError(msg)
        if total > MAX_REFERENCES:
            msg = f"MiniMax H3 supports up to {MAX_REFERENCES} references in total, got {total}."
            raise ValueError(msg)

    async def aprocess(self) -> None:
        try:
            await super().aprocess()
        finally:
            helpers = self._reference_video_helpers
            self._reference_video_helpers = []
            await adelete_uploaded_artifacts(helpers, node_name=self.name)

    async def _build_payload(self) -> dict[str, Any]:
        """Build the request payload for the MiniMax v2 video API."""
        params = self._get_parameters()
        self._validate_parameters(params)

        mode = params["mode"]
        match mode:
            case GenerationMode.TEXT:
                media = []
            case GenerationMode.FRAMES:
                media = await self._frame_items(params)
            case GenerationMode.REFERENCES:
                media = await self._reference_items(params)
            case _:
                msg = f"Unknown mode {mode!r}."
                raise ValueError(msg)

        payload: dict[str, Any] = {
            "model": params["model"],
            "content": [{"type": "text", "text": params["prompt"]}, *media],
            "resolution": params["resolution"],
            "duration": int(params["duration"]),
            "generate_audio": bool(params["generate_audio"]),
        }
        # With a frame the output always follows the image, and MiniMax ignores a ratio.
        if mode != GenerationMode.FRAMES:
            payload["ratio"] = params["ratio"]
        return payload

    async def _frame_items(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        items = [
            await self._inline_item(params[role], kind="image", role=role, label=label)
            for role, label in (("first_frame", "'First Frame'"), ("last_frame", "'Last Frame'"))
            if params[role]
        ]
        self._validate_inline_size(items)
        return items

    async def _reference_items(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        items = [
            await self._inline_item(value, kind="image", role="reference_image", label=f"'Reference Images' item {i}")
            for i, value in enumerate(params[REFERENCE_IMAGES_PARAMETER], start=1)
        ]
        audio_items = [
            await self._inline_item(value, kind="audio", role="reference_audio", label=f"'Reference Audio' item {i}")
            for i, value in enumerate(params[REFERENCE_AUDIO_PARAMETER], start=1)
        ]
        self._validate_inline_size([*items, *audio_items])

        # Uploaded rather than sent inline, since a video can be too large for the request. Kept on
        # the node so aprocess deletes these uploads, including after a failed run.
        self._reference_video_helpers = public_list_item_helpers(
            self,
            params[REFERENCE_VIDEOS_PARAMETER],
            name=REFERENCE_VIDEOS_PARAMETER,
            disclaimer_message=VIDEO_UPLOAD_DISCLAIMER,
        )
        video_urls = await gather_limited(
            [helper.aget_public_url_for_parameter() for helper in self._reference_video_helpers]
        )
        items.extend(
            {"type": "video_url", "video_url": {"url": video_url}, "role": "reference_video"}
            for video_url in video_urls
        )
        return [*items, *audio_items]

    @staticmethod
    def _validate_inline_size(items: list[dict[str, Any]]) -> None:
        inline_bytes = sum(len(item[item["type"]]["url"]) for item in items)
        if inline_bytes > MAX_INLINE_MEDIA_BYTES:
            msg = (
                f"The images and audio come to {inline_bytes / 1024 / 1024:.0f} MB once encoded, over MiniMax's "
                f"{MAX_INLINE_MEDIA_BYTES // 1024 // 1024} MB request limit. Use fewer or smaller files."
            )
            raise ValueError(msg)

    async def _inline_item(self, value: Any, *, kind: MediaKind, role: str, label: str) -> dict[str, Any]:
        """A content item carrying ``value`` as a data URI."""
        url = await prepare_media_data_uri(value, kind=kind, node_name=self.name)
        if not url:
            msg = f"{label} could not be loaded. Check that the file exists and is a supported {kind}."
            raise ValueError(msg)
        item_type = f"{kind}_url"
        return {"type": item_type, item_type: {"url": url}, "role": role}

    async def _parse_result(self, result_json: dict[str, Any], generation_id: str) -> None:  # noqa: ARG002
        await self._save_generated_media(
            generation_id,
            "video",
            lambda v, n: VideoUrlArtifact(value=v, name=n),
            kind=ArtifactKind.VIDEO,
        )

    def _set_safe_defaults(self) -> None:
        """Set safe default values for outputs."""
        self.parameter_output_values["generation_id"] = ""
        self.parameter_output_values["provider_response"] = None
        self.parameter_output_values["video"] = None
