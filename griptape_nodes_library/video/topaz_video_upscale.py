from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from griptape.artifacts.video_url_artifact import VideoUrlArtifact
from griptape_nodes.exe_types.core_types import Parameter, ParameterMode
from griptape_nodes.exe_types.param_components.artifact_url.public_artifact_url_parameter import (
    PublicArtifactUrlParameter,
)
from griptape_nodes.exe_types.param_components.project_file_parameter import ProjectFileParameter
from griptape_nodes.exe_types.param_types.parameter_dict import ParameterDict
from griptape_nodes.exe_types.param_types.parameter_float import ParameterFloat
from griptape_nodes.exe_types.param_types.parameter_int import ParameterInt
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.exe_types.param_types.parameter_video import ParameterVideo
from griptape_nodes.traits.options import Options
from griptape_nodes.traits.slider import Slider

from griptape_nodes_library.proxy import ArtifactKind
from griptape_nodes_library.video.topaz_video_base import TopazVideoBase

logger = logging.getLogger("griptape_nodes")

__all__ = ["TopazVideoUpscale"]

MODEL_MAPPING = {
    "Starlight 2.7": "topaz-video-sl-2.7",
    "Starlight Precise 2.6": "topaz-video-slp-2.6",
    "Starlight Precise 2.5": "topaz-video-slp-2.5",
    "Astra 2": "topaz-video-ast-2",
}

STARLIGHT_2_7 = "Starlight 2.7"

DEFAULT_MODEL = STARLIGHT_2_7


class TopazVideoFamily(StrEnum):
    """Which Topaz video model family a selection belongs to.

    The frame cap and the creative controls are properties of the family rather than of
    the individual version. The output ceiling is not: see ``OUTPUT_LIMITS``. The values
    are the display spelling so they interpolate straight into error prose.
    """

    STARLIGHT = "Starlight"
    ASTRA = "Astra"


# Kept as a second table rather than folded into MODEL_MAPPING: a flat
# `display name -> api id` MODEL_MAPPING is the convention across every video node in
# this library, and reshaping it here would cost more than it buys for four entries.
# `test_every_model_has_a_registered_family` guards the two against drifting.
MODEL_FAMILIES = {
    STARLIGHT_2_7: TopazVideoFamily.STARLIGHT,
    "Starlight Precise 2.6": TopazVideoFamily.STARLIGHT,
    "Starlight Precise 2.5": TopazVideoFamily.STARLIGHT,
    "Astra 2": TopazVideoFamily.ASTRA,
}

# Astra's creative controls. These ride *inside* a `filters` entry rather than at the
# top level of the payload. Starlight accepts none of them.
ASTRA_FILTER_PARAMS = ("prompt", "creativity", "sharp")

# Starlight models that accept a decimal `sharpness` filter. A property of the version
# rather than the family: Topaz documents it for Precise 2.6 and not for 2.5. Starlight
# 2.7's is a whole number on a different scale, so it has its own `sharpness_level`.
# https://developer.topazlabs.com/video-models/starlight/starlight-precise-2.6
SHARPNESS_MODELS = frozenset({"Starlight Precise 2.6"})

# Topaz caps a Starlight job at 9000 frames. The proxy clamps the *billed* volume to
# match, so exceeding it does not overcharge -- but Topaz still rejects the job, and
# failing here is cheaper than discovering it after the upload.
MAX_STARLIGHT_FRAMES = 9000

MAX_ASTRA_FRAMES = 9000
# A prompt drops Astra's ceiling by 20x. As with Starlight the proxy only clamps what
# it *bills*; the job still reaches Topaz, which rejects it.
MAX_ASTRA_FRAMES_WITH_PROMPT = 450

# Topaz's documented hard output ceiling for Starlight Precise:
# https://docs.topazlabs.com/video-ai/project-starlight
STARLIGHT_MAX_OUTPUT_PIXELS = 3840 * 2160

# Starlight 2.7's ceiling is per side rather than by area, so it reaches DCI 4K (4096x2160).
# https://developer.topazlabs.com/video-models/upscaling-and-enhancement/generative/starlight-2.7.md
STARLIGHT_2_7_MAX_SIDE = 4096


@dataclass(frozen=True)
class OutputLimit:
    """A model's hard output ceiling: a total area, a length for each side, or neither."""

    max_pixels: int | None = None
    max_side: int | None = None


# Topaz publishes a hard output ceiling for Starlight and none for Astra, and the proxy
# enforces neither -- so Astra has no limit here rather than an invented one that would
# reject jobs Topaz may well accept.
OUTPUT_LIMITS: dict[str, OutputLimit] = {
    STARLIGHT_2_7: OutputLimit(max_side=STARLIGHT_2_7_MAX_SIDE),
    "Starlight Precise 2.6": OutputLimit(max_pixels=STARLIGHT_MAX_OUTPUT_PIXELS),
    "Starlight Precise 2.5": OutputLimit(max_pixels=STARLIGHT_MAX_OUTPUT_PIXELS),
    "Astra 2": OutputLimit(),
}


class ResizeMode(StrEnum):
    """How the output resolution is derived from the source."""

    WIDTH = "width"
    HEIGHT = "height"
    WIDTH_HEIGHT = "width and height"
    PERCENTAGE = "percentage"


class TopazVideoUpscale(TopazVideoBase):
    """Upscale a video with Topaz Starlight or Astra 2 via the Griptape Cloud model proxy.

    Both families share the source probing and the resize modes. Astra additionally
    accepts three creative controls (prompt, creativity, sharp), which are shown
    only while an Astra model is selected. Starlight 2.7 and Precise 2.6 each accept a
    sharpness control on a scale of their own, shown only while that model is selected.

    Inputs:
        - video (VideoUrlArtifact): source video to upscale (sent as a base64 data URI)

    Outputs:
        - video_output (VideoUrlArtifact): the upscaled video, saved to project storage
        - generation_id (str): Griptape Cloud generation id
        - provider_response (dict): the provider's result payload
        - was_successful (bool) / result_details (str): execution status
    """

    SERVICE_NAME = "Griptape"
    API_KEY_NAME = "GT_CLOUD_API_KEY"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.category = "video"
        self.description = "Upscale a video using Topaz Starlight or Astra 2 via the Griptape model proxy."

        # INPUTS / PROPERTIES

        model_param = ParameterString(
            name="model",
            default_value=DEFAULT_MODEL,
            tooltip="Topaz video model to upscale with. Astra adds creative controls; Starlight 2.7 and Precise 2.6 add sharpness.",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            traits={Options(choices=list(MODEL_MAPPING.keys()))},
        )
        self.add_parameter(model_param)

        # Starlight 2.7 only. 5 is Topaz's own default.
        self.add_parameter(
            ParameterInt(
                name="sharpness_level",
                default_value=5,
                tooltip=(
                    "Starlight 2.7 only. How much sharpening the model applies: 1 gives a softer, "
                    "natural look, 5 the sharpest detail. 3 is about the same as 1.0 on Starlight Precise 2.6."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                slider=True,
                min_val=1,
                max_val=5,
            )
        )

        # Starlight Precise 2.6 only. 5.0 is Topaz's own default, so leaving the slider
        # alone produces the same output as not sending the field.
        sharpness_param = ParameterFloat(
            name="sharpness",
            default_value=5.0,
            tooltip=(
                "Starlight Precise 2.6 only. How much sharpening the model applies: "
                "1.0 gives a softer, natural look, 5.0 the sharpest generative detail."
            ),
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            hide=True,
        )
        sharpness_param.add_trait(Slider(min_val=1.0, max_val=5.0))
        self.add_parameter(sharpness_param)

        # Astra only. Hidden by default because the default model is Starlight, and
        # declaring them hidden matters beyond tidiness: a visible prompt box under
        # Starlight would silently do nothing, since Starlight never sends Astra's filters.
        prompt_param = ParameterString(
            name="prompt",
            default_value="",
            tooltip=(
                "Astra only. A description of the detail to generate. Setting one drops Topaz's "
                f"frame cap from {MAX_ASTRA_FRAMES:,} to {MAX_ASTRA_FRAMES_WITH_PROMPT}."
            ),
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            multiline=True,
            placeholder_text="Optional: describe the detail Astra should generate...",
            hide=True,
        )
        self.add_parameter(prompt_param)

        creativity_param = ParameterFloat(
            name="creativity",
            default_value=0.5,
            tooltip="Astra only. 0.0 stays faithful to the source; 1.0 invents the most new detail.",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            hide=True,
        )
        creativity_param.add_trait(Slider(min_val=0.0, max_val=1.0))
        self.add_parameter(creativity_param)

        sharp_param = ParameterFloat(
            name="sharp",
            default_value=0.5,
            tooltip="Astra only. Pre-enhance sharpness: 0.0 blurs, 0.5 passes through unchanged, 1.0 sharpens.",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            hide=True,
        )
        sharp_param.add_trait(Slider(min_val=0.0, max_val=1.0))
        self.add_parameter(sharp_param)

        # Topaz downloads the source itself rather than receiving it in the request
        # body -- a video is far too large to base64 into JSON. This uploads the
        # input to Griptape Cloud storage and hands back a public URL, which
        # `_build_payload` passes through as `source.external`. An input that is
        # already a public http(s) URL is passed through without re-uploading.
        self._public_video_url_parameter = PublicArtifactUrlParameter(
            node=self,
            artifact_url_parameter=ParameterVideo(
                name="video",
                tooltip="Source video to upscale",
                allowed_modes={ParameterMode.INPUT},
                hide_property=True,
                ui_options={"display_name": "input video"},
            ),
            disclaimer_message="Topaz Labs fetches the video from this URL to perform the upscale.",
        )
        self._public_video_url_parameter.add_input_parameters()

        resize_mode_param = ParameterString(
            name="resize_mode",
            default_value=ResizeMode.PERCENTAGE,
            tooltip="How to derive the output resolution from the source.",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            traits={Options(choices=[m.value for m in ResizeMode])},
        )
        self.add_parameter(resize_mode_param)

        target_size_param = ParameterInt(
            name="target_size",
            default_value=1920,
            tooltip="Target size in pixels for the width or height mode. The other dimension scales to preserve aspect ratio.",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            hide=True,
        )
        target_size_param.add_trait(Slider(min_val=2, max_val=STARLIGHT_2_7_MAX_SIDE))
        self.add_parameter(target_size_param)

        target_width_param = ParameterInt(
            name="target_width",
            default_value=3840,
            tooltip="Output width in pixels. Rounded down to an even number.",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            hide=True,
        )
        target_width_param.add_trait(Slider(min_val=2, max_val=STARLIGHT_2_7_MAX_SIDE))
        self.add_parameter(target_width_param)

        target_height_param = ParameterInt(
            name="target_height",
            default_value=2160,
            tooltip="Output height in pixels. Rounded down to an even number.",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            hide=True,
        )
        target_height_param.add_trait(Slider(min_val=2, max_val=STARLIGHT_2_7_MAX_SIDE))
        self.add_parameter(target_height_param)

        percentage_param = ParameterInt(
            name="percentage",
            default_value=200,
            tooltip="Upscale the source resolution by this percentage (e.g. 200 doubles it).",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
        )
        percentage_param.add_trait(Slider(min_val=100, max_val=400))
        self.add_parameter(percentage_param)

        # OUTPUTS

        self.add_parameter(
            ParameterDict(
                name="provider_response",
                tooltip="Response from API (latest polling response)",
                allowed_modes={ParameterMode.OUTPUT},
                hide_property=True,
                hide=True,
            )
        )

        self.add_parameter(
            ParameterVideo(
                name="video_output",
                tooltip="The upscaled video",
                allowed_modes={ParameterMode.OUTPUT, ParameterMode.PROPERTY},
                settable=False,
                ui_options={"pulse_on_run": True},
            )
        )

        self._output_file = ProjectFileParameter(
            node=self,
            name="output_file",
            default_filename="topaz_video_upscale.mp4",
        )
        self._output_file.add_parameter()

        self._create_status_parameters(
            result_details_tooltip="Details about the upscale result or any errors",
            result_details_placeholder="Upscale status and details will appear here.",
            parameter_group_initially_collapsed=True,
        )

        self.set_initial_node_size(height=400)
        # All three run here, after every add_parameter: show/hide silently no-ops on a
        # name that does not exist yet, so refreshing earlier would leave Astra's
        # controls hidden forever with no error to point at.
        self._update_model_visibility()
        self._update_prompt_badge()
        self._update_limit_badge()

    # -- model routing -----------------------------------------------------

    def _get_api_model_id(self) -> str:
        model_name = self.get_parameter_value("model") or DEFAULT_MODEL
        return MODEL_MAPPING.get(model_name, MODEL_MAPPING[DEFAULT_MODEL])

    def _family(self) -> TopazVideoFamily:
        """Which family the selected model belongs to.

        Raises rather than defaulting: an unmapped name means MODEL_MAPPING and
        MODEL_FAMILIES have drifted, and quietly billing at another model's rate is a
        worse outcome than a loud failure. The Options trait makes an off-list value
        unreachable from the UI anyway.
        """
        model_name = self.get_parameter_value("model") or DEFAULT_MODEL
        family = MODEL_FAMILIES.get(model_name)
        if family is None:
            msg = f"No model family is registered for {model_name!r}."
            raise ValueError(msg)
        return family

    def _is_starlight_2_7(self) -> bool:
        return (self.get_parameter_value("model") or DEFAULT_MODEL) == STARLIGHT_2_7

    def _supports_sharpness(self) -> bool:
        return (self.get_parameter_value("model") or DEFAULT_MODEL) in SHARPNESS_MODELS

    def _has_prompt(self) -> bool:
        """Whether a prompt will actually reach Topaz.

        Mirrors the proxy's own truthiness test on ``filters[].prompt`` so the cap
        enforced here can never disagree with the cap the proxy bills against.
        """
        return bool((self.get_parameter_value("prompt") or "").strip())

    # -- UI reactions ------------------------------------------------------

    def set_parameter_value(
        self,
        param_name: str,
        value: Any,
        *,
        initial_setup: bool = False,
        emit_change: bool = True,
        skip_before_value_set: bool = False,
    ) -> None:
        super().set_parameter_value(
            param_name,
            value,
            initial_setup=initial_setup,
            emit_change=emit_change,
            skip_before_value_set=skip_before_value_set,
        )

        # Workflow loading restores values with initial_setup, which skips
        # after_value_set. A workflow saved before `sharpness` existed carries no hide
        # state for it, so without this it would load visible under every model.
        if initial_setup and param_name == "model":
            self._update_model_visibility()

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        super().after_value_set(parameter, value)

        # Unlike the other match statements in this file, the wildcard here must be a
        # no-op rather than a raise: `parameter.name` is an open set -- `video`,
        # `output_file` and every status parameter also land here.
        match parameter.name:
            case "model":
                self._update_model_visibility()
                self._update_prompt_badge()
                self._update_limit_badge()
            case "resize_mode":
                self._update_resize_visibility(value)
                self._update_limit_badge()
            case "target_size" | "target_width" | "target_height" | "percentage":
                self._update_limit_badge()
            case "prompt":
                self._update_prompt_badge()
            case _:
                return

    def _update_resize_visibility(self, mode: Any) -> None:
        match mode:
            case ResizeMode.WIDTH | ResizeMode.HEIGHT:
                self.show_parameter_by_name("target_size")
                self.hide_parameter_by_name(["target_width", "target_height", "percentage"])
            case ResizeMode.WIDTH_HEIGHT:
                self.hide_parameter_by_name(["target_size", "percentage"])
                self.show_parameter_by_name(["target_width", "target_height"])
            case ResizeMode.PERCENTAGE:
                self.hide_parameter_by_name(["target_size", "target_width", "target_height"])
                self.show_parameter_by_name("percentage")
            case _:
                msg = f"Unknown resize mode: {mode!r}"
                raise ValueError(msg)

    def _update_model_visibility(self) -> None:
        """Show the creative controls only for the model that accepts them."""
        match self._family():
            case TopazVideoFamily.ASTRA:
                self.show_parameter_by_name(list(ASTRA_FILTER_PARAMS))
            case TopazVideoFamily.STARLIGHT:
                self.hide_parameter_by_name(list(ASTRA_FILTER_PARAMS))
            case family:
                msg = f"Unknown model family: {family!r}"
                raise ValueError(msg)

        if self._supports_sharpness():
            self.show_parameter_by_name("sharpness")
        else:
            self.hide_parameter_by_name("sharpness")

        if self._is_starlight_2_7():
            self.show_parameter_by_name("sharpness_level")
        else:
            self.hide_parameter_by_name("sharpness_level")

    def _update_prompt_badge(self) -> None:
        """State Astra's prompt-dependent frame cap while the graph is still being wired.

        The source frame count is not knowable in the editor -- the video usually
        arrives over a connection and is not probed until the node runs -- so this
        states the cap rather than testing against it. ``_build_payload`` remains the
        authority that actually enforces it.
        """
        param = self.get_parameter_by_name("prompt")
        if param is None or self._family() is not TopazVideoFamily.ASTRA:
            return

        if self._has_prompt():
            param.set_badge(
                variant="warning",
                title=f"Caps this job at {MAX_ASTRA_FRAMES_WITH_PROMPT} frames",
                message=(
                    f"Topaz caps a *prompted* Astra job at {MAX_ASTRA_FRAMES_WITH_PROMPT} frames "
                    f"(~15 seconds at 30fps). Clear the prompt to allow up to {MAX_ASTRA_FRAMES:,}."
                ),
            )
        else:
            param.set_badge(
                variant="note",
                title=f"A prompt drops the cap to {MAX_ASTRA_FRAMES_WITH_PROMPT} frames",
                message=(
                    f"Without a prompt Astra accepts up to {MAX_ASTRA_FRAMES:,} frames. Adding one "
                    f"drops Topaz's cap to {MAX_ASTRA_FRAMES_WITH_PROMPT} (~15 seconds at 30fps)."
                ),
            )

    def _output_limit_problem(self, width: int, height: int) -> str | None:
        """How ``width`` x ``height`` exceeds the selected model's output ceiling, or None if it fits."""
        model_name = self.get_parameter_value("model") or DEFAULT_MODEL
        limit = OUTPUT_LIMITS[model_name]

        if limit.max_side is not None and max(width, height) > limit.max_side:
            return f"{width}x{height} is over {model_name}'s {limit.max_side}-pixel hard limit on each side"

        pixels = width * height
        if limit.max_pixels is not None and pixels > limit.max_pixels:
            return (
                f"{width}x{height} is {pixels:,} pixels, over {model_name}'s "
                f"{limit.max_pixels:,}-pixel (3840x2160) hard limit"
            )

        return None

    def _update_limit_badge(self) -> None:
        """Warn when the requested output exceeds the model's hard ceiling.

        Only width-and-height mode can be checked here: it is the one mode whose output
        pixel count follows from numbers already on the node. The other modes scale off
        the source, which is not probed until the node runs, and ``_resolve_output_size``
        is the authority that catches them.
        """
        param = self.get_parameter_by_name("resize_mode")
        if param is None:
            return

        mode = self.get_parameter_value("resize_mode") or ResizeMode.PERCENTAGE
        width = self.get_parameter_value("target_width") or 0
        height = self.get_parameter_value("target_height") or 0

        # `mode` arrives from the UI as a plain string, so compare by value, not identity.
        if mode != ResizeMode.WIDTH_HEIGHT or width <= 0 or height <= 0:
            param.clear_badge()
            return

        problem = self._output_limit_problem(width, height)
        if problem is None:
            param.clear_badge()
            return

        param.set_badge(
            variant="error",
            title="Exceeds Topaz's output limit",
            message=f"{problem}. The node will fail rather than submit this to Topaz.",
        )

    # -- output size -------------------------------------------------------

    @staticmethod
    def _to_even(value: int) -> int:
        """Round down to an even number -- odd dimensions break yuv420 encoding."""
        return max(2, value - (value % 2))

    def _output_resolution(self, source_width: int, source_height: int) -> tuple[int, int]:
        mode = self.get_parameter_value("resize_mode") or ResizeMode.PERCENTAGE

        match mode:
            case ResizeMode.WIDTH:
                target = self.get_parameter_value("target_size") or 0
                if target <= 0:
                    msg = f"'target_size' must be positive when resize_mode is width (got {target})."
                    raise ValueError(msg)
                height = round(source_height * (target / source_width))
                width, height = self._to_even(int(target)), self._to_even(height)
            case ResizeMode.HEIGHT:
                target = self.get_parameter_value("target_size") or 0
                if target <= 0:
                    msg = f"'target_size' must be positive when resize_mode is height (got {target})."
                    raise ValueError(msg)
                width = round(source_width * (target / source_height))
                width, height = self._to_even(width), self._to_even(int(target))
            case ResizeMode.WIDTH_HEIGHT:
                target_width = self.get_parameter_value("target_width") or 0
                target_height = self.get_parameter_value("target_height") or 0
                if target_width <= 0 or target_height <= 0:
                    msg = (
                        f"'target_width' and 'target_height' must both be positive when resize_mode is "
                        f"'width and height' (got {target_width}x{target_height})."
                    )
                    raise ValueError(msg)
                width, height = self._to_even(int(target_width)), self._to_even(int(target_height))
            case ResizeMode.PERCENTAGE:
                pct = self.get_parameter_value("percentage") or 0
                if pct <= 0:
                    msg = f"'percentage' must be positive (got {pct})."
                    raise ValueError(msg)
                width = self._to_even(int(source_width * pct / 100))
                height = self._to_even(int(source_height * pct / 100))
            case _:
                msg = f"Unknown resize mode: {mode!r}"
                raise ValueError(msg)

        problem = self._output_limit_problem(width, height)
        if problem is not None:
            msg = f"The output size {problem}. Choose a smaller size."
            raise ValueError(msg)

        return width, height

    # -- request -----------------------------------------------------------

    async def _build_payload(self) -> dict[str, Any]:
        video = self.get_parameter_value("video")
        if not video:
            msg = "Connect a video to 'input video' to upscale."
            raise ValueError(msg)

        source = await self._inspect_source(video)
        source_width = source.metadata.dimensions.width
        source_height = source.metadata.dimensions.height

        max_frames = self._max_frames()
        if source.frame_count > max_frames:
            msg = (
                f"The input video has {source.frame_count} frames, over {self._family()}'s "
                f"{max_frames}-frame limit{self._frame_cap_hint()}. Trim or split the video first."
            )
            raise ValueError(msg)

        output_width, output_height = self._output_resolution(source_width, source_height)

        # Uploaded last: there is no point paying for an upload if the clip or the
        # requested size turns out to be unusable.
        source_payload = await self._source_payload(source)

        logger.info(
            "%s upscaling %dx%d (%d frames) to %dx%d",
            self.name,
            source_width,
            source_height,
            source.frame_count,
            output_width,
            output_height,
        )

        payload: dict[str, Any] = {
            "source": source_payload,
            "output": {"resolution": {"width": output_width, "height": output_height}},
        }

        filters = self._build_filters()
        if filters is not None:
            payload["filters"] = filters

        return payload

    def _build_filters(self) -> list[dict[str, Any]] | None:
        """The model's creative controls, as the single ``filters`` entry Topaz expects.

        No ``model`` key is sent. The proxy passes filter dicts through verbatim and
        stamps the routed code onto the first entry itself when none carries one, so
        omitting it sidesteps the "filters[].model must match the requested model"
        rejection -- and means this node never has to know that the code is the id
        minus its "topaz-video-" prefix.

        Returns None rather than an empty list for a Starlight model with no controls:
        the proxy rejects ``filters: []`` outright, and synthesizes the entry itself when
        the key is omitted.
        """
        match self._family():
            case TopazVideoFamily.STARLIGHT:
                if self._is_starlight_2_7():
                    return [{"sharpness": int(self.get_parameter_value("sharpness_level"))}]
                if not self._supports_sharpness():
                    return None
                return [{"sharpness": float(self.get_parameter_value("sharpness"))}]
            case TopazVideoFamily.ASTRA:
                # float() because a value arriving over a connection or a workflow
                # round-trip can be an int, and `json.dumps(1)` emits `1` against a
                # field Topaz documents as a decimal.
                creative: dict[str, Any] = {
                    "creativity": float(self.get_parameter_value("creativity")),
                    "sharp": float(self.get_parameter_value("sharp")),
                }
                # Omitted rather than sent blank: the proxy decides whether the job is
                # "prompted" -- and which frame cap to bill against -- from the
                # truthiness of this key.
                prompt = (self.get_parameter_value("prompt") or "").strip()
                if prompt:
                    creative["prompt"] = prompt
                return [creative]
            case family:
                msg = f"Unknown model family: {family!r}"
                raise ValueError(msg)

    def _max_frames(self) -> int:
        match self._family():
            case TopazVideoFamily.STARLIGHT:
                return MAX_STARLIGHT_FRAMES
            case TopazVideoFamily.ASTRA:
                return MAX_ASTRA_FRAMES_WITH_PROMPT if self._has_prompt() else MAX_ASTRA_FRAMES
            case family:
                msg = f"Unknown model family: {family!r}"
                raise ValueError(msg)

    def _frame_cap_hint(self) -> str:
        """Name the way out when the cap is the prompt's doing rather than the clip's."""
        if self._family() is TopazVideoFamily.ASTRA and self._has_prompt():
            return f" for a prompted job (clearing the prompt raises it to {MAX_ASTRA_FRAMES:,})"
        return ""

    # -- result ------------------------------------------------------------

    async def _parse_result(self, _result_json: dict[str, Any], generation_id: str) -> None:
        """Save the hosted upscaled video."""
        await self._save_generated_media(
            generation_id,
            "video_output",
            lambda v, n: VideoUrlArtifact(value=v, name=n),
            kind=ArtifactKind.VIDEO,
            action="upscaled",
        )
