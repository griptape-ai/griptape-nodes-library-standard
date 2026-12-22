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
from griptape_nodes.exe_types.param_components.model_access_component import ModelAccessComponent
from griptape_nodes.exe_types.param_components.project_file_parameter import ProjectFileParameter
from griptape_nodes.exe_types.param_types.parameter_dict import ParameterDict
from griptape_nodes.exe_types.param_types.parameter_float import ParameterFloat
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.exe_types.param_types.parameter_video import ParameterVideo
from griptape_nodes.traits.options import Options

from griptape_nodes_library.proxy import ArtifactKind
from griptape_nodes_library.video.topaz_video_base import TopazVideoBase

logger = logging.getLogger("griptape_nodes")

__all__ = ["TopazHyperion"]

HDR_MODEL = "topaz-video-hyp-3"
BIT_DEPTH_MODEL = "topaz-video-hbd-1"
MODEL_CHOICES = [HDR_MODEL, BIT_DEPTH_MODEL]
DEFAULT_MODEL = HDR_MODEL

# Hyperion 3 Bit-Depth's controls, by parameter name: (Topaz's default, tooltip). The names
# are Topaz's own filter fields, and every one runs from 0.0 to 1.0.
# https://developer.topazlabs.com/video-models/other-utilities/hyperion-3-bit-depth.md
BIT_DEPTH_CONTROLS: dict[str, tuple[float, str]] = {
    "quant_strength": (0.5, "How much banding to remove."),
    "noise_strength": (0.0, "How much noise and grain to remove."),
    "compression_strength": (0.5, "How much compression artifacting to remove."),
    "max_value_increase": (0.0, "How far to extend the brightest values beyond the SDR range."),
    "min_value_decrease": (0.0, "How far to extend the darkest values beyond the SDR range."),
}


class OutputFormat(StrEnum):
    """How the result is encoded. The values are the dropdown's labels."""

    H265 = "H.265 10-bit (mp4)"
    PRORES_422_HQ = "ProRes 422 HQ 10-bit (mov)"
    PRORES_4444_XQ = "ProRes 4444 XQ 12-bit (mov)"


@dataclass(frozen=True)
class OutputEncoding:
    """The payload's ``output`` fields for one format, which only work in these combinations."""

    video_encoder: str
    video_profile: str | None
    container: str


# Every format Topaz offers that keeps the added bit depth, bar EXR. ProRes always names its
# profile, because Topaz falls back to 422 Standard without one.
OUTPUT_ENCODINGS: dict[OutputFormat, OutputEncoding] = {
    OutputFormat.H265: OutputEncoding("H265", None, "mp4"),
    OutputFormat.PRORES_422_HQ: OutputEncoding("ProRes", "422 HQ", "mov"),
    OutputFormat.PRORES_4444_XQ: OutputEncoding("ProRes", "4444 XQ", "mov"),
}

DEFAULT_OUTPUT_FORMAT = OutputFormat.H265


def _default_filename(output_format: OutputFormat) -> str:
    return f"topaz_hyperion.{OUTPUT_ENCODINGS[output_format].container}"


class TopazHyperion(TopazVideoBase):
    """Convert an SDR video to HDR, or raise its bit depth, with Topaz Hyperion 3.

    Neither model changes the resolution or the frame rate. Hyperion 3 HDR is fully
    automatic; Hyperion 3 Bit-Depth has cleanup and range controls, shown only while it is
    selected.

    Inputs:
        - video (VideoUrlArtifact): source SDR video
        - model (str): Hyperion 3 HDR or Hyperion 3 Bit-Depth
        - output_format (str): codec, bit depth and container of the result

    Outputs:
        - video_output (VideoUrlArtifact): the converted video, saved to project storage
        - generation_id (str): Griptape Cloud generation id
        - provider_response (dict): the provider's result payload
        - was_successful (bool) / result_details (str): execution status
    """

    SERVICE_NAME = "Griptape"
    API_KEY_NAME = "GT_CLOUD_API_KEY"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.category = "video"
        self.description = "Convert an SDR video to HDR, or raise its bit depth, using Topaz Hyperion 3."

        # INPUTS / PROPERTIES

        model_param = ParameterString(
            name="model",
            default_value=DEFAULT_MODEL,
            tooltip=(
                "Hyperion 3 HDR expands brightness and color for HDR displays. Hyperion 3 Bit-Depth keeps the "
                "original brightness and adds precision for grading and compositing."
            ),
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
        )
        self.add_parameter(model_param)
        self._model_access = ModelAccessComponent(
            node=self,
            parameter=model_param,
            model_choices=MODEL_CHOICES,
            default_model=DEFAULT_MODEL,
        )

        # Topaz downloads the source itself rather than receiving it in the request
        # body. This uploads the input to Griptape Cloud storage and hands back a public
        # URL; an input that is already a public http(s) URL is passed through.
        self._public_video_url_parameter = PublicArtifactUrlParameter(
            node=self,
            artifact_url_parameter=ParameterVideo(
                name="video",
                tooltip="Source SDR video to convert",
                allowed_modes={ParameterMode.INPUT},
                hide_property=True,
                ui_options={"display_name": "input video"},
            ),
            disclaimer_message="Topaz Labs fetches the video from this URL to perform the conversion.",
        )
        self._public_video_url_parameter.add_input_parameters()

        self.add_parameter(
            ParameterString(
                name="output_format",
                default_value=DEFAULT_OUTPUT_FORMAT.value,
                tooltip=(
                    "How to encode the result. H.265 is the smallest and plays in the most places. ProRes is for "
                    "editing and grading, and its files are many times larger."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=[f.value for f in OutputFormat])},
            )
        )

        for name, (default, tooltip) in BIT_DEPTH_CONTROLS.items():
            self.add_parameter(
                ParameterFloat(
                    name=name,
                    default_value=default,
                    tooltip=f"Hyperion 3 Bit-Depth only. {tooltip}",
                    allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                    slider=True,
                    min_val=0.0,
                    max_val=1.0,
                    hide=True,
                )
            )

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
                tooltip="The converted video",
                allowed_modes={ParameterMode.OUTPUT, ParameterMode.PROPERTY},
                settable=False,
                ui_options={"pulse_on_run": True},
            )
        )

        self._output_file = ProjectFileParameter(
            node=self,
            name="output_file",
            default_filename=_default_filename(DEFAULT_OUTPUT_FORMAT),
        )
        self._output_file.add_parameter()

        self._create_status_parameters(
            result_details_tooltip="Details about the conversion result or any errors",
            result_details_placeholder="Conversion status and details will appear here.",
            parameter_group_initially_collapsed=True,
        )

        self.set_initial_node_size(height=400)
        # A license that denies the default model moves a new node to Bit-Depth before its
        # controls exist, so they are still hidden here.
        self._update_control_visibility()

    # -- UI reactions ------------------------------------------------------

    def set_parameter_value(self, param_name: str, value: Any, **kwargs: Any) -> None:
        super().set_parameter_value(param_name, value, **kwargs)
        # Workflow loading restores values with initial_setup, which skips after_value_set.
        if kwargs.get("initial_setup", False) and param_name == "model":
            self._update_control_visibility()

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        super().after_value_set(parameter, value)
        if parameter.name == "model":
            self._update_control_visibility()
        elif parameter.name == "output_format":
            self._sync_output_filename()

    def _update_control_visibility(self) -> None:
        if self._get_selected_model_id() == BIT_DEPTH_MODEL:
            self.show_parameter_by_name(list(BIT_DEPTH_CONTROLS))
        else:
            self.hide_parameter_by_name(list(BIT_DEPTH_CONTROLS))

    def _sync_output_filename(self) -> None:
        """Match the default filename's extension to the format. A name the user typed is left alone."""
        current = self.get_parameter_value("output_file")
        filename = _default_filename(self._output_format())
        if current == filename or current not in {_default_filename(f) for f in OutputFormat}:
            return
        self.set_parameter_value("output_file", filename)
        self.publish_update_to_parameter("output_file", filename)

    # -- request -----------------------------------------------------------

    def _output_format(self) -> OutputFormat:
        return OutputFormat(self.get_parameter_value("output_format") or DEFAULT_OUTPUT_FORMAT)

    async def _build_payload(self) -> dict[str, Any]:
        video = self.get_parameter_value("video")
        if not video:
            msg = "Connect a video to 'input video' to convert."
            raise ValueError(msg)

        encoding = OUTPUT_ENCODINGS[self._output_format()]
        source = await self._inspect_source(video)
        source_payload = await self._source_payload(source)

        # Topaz renders at the source size whatever this says, but charges for this size.
        output: dict[str, Any] = {
            "resolution": source_payload["resolution"],
            "videoEncoder": encoding.video_encoder,
            "container": encoding.container,
        }
        if encoding.video_profile is not None:
            output["videoProfile"] = encoding.video_profile

        payload: dict[str, Any] = {"source": source_payload, "output": output}
        # Hyperion 3 HDR has no controls, and the proxy adds the filter entry itself when
        # `filters` is absent. It also names the model in an entry that has none.
        if self._get_selected_model_id() == BIT_DEPTH_MODEL:
            payload["filters"] = [{name: float(self.get_parameter_value(name)) for name in BIT_DEPTH_CONTROLS}]

        return payload

    # -- result ------------------------------------------------------------

    def _direct_download_result_urls(self, result_json: dict[str, Any]) -> list[tuple[str, str]]:
        """Topaz's own link to the result, for a ProRes file too large for Griptape Cloud to host."""
        download = result_json.get("download")
        url = download.get("url") if isinstance(download, dict) else None
        return [(ArtifactKind.VIDEO, url)] if isinstance(url, str) and url else []

    async def _parse_result(self, _result_json: dict[str, Any], generation_id: str) -> None:
        """Save the hosted converted video."""
        await self._save_generated_media(
            generation_id,
            "video_output",
            lambda v, n: VideoUrlArtifact(value=v, name=n),
            kind=ArtifactKind.VIDEO,
            action="converted",
        )
