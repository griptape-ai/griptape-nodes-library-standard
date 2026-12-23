from __future__ import annotations

import pytest

from griptape_nodes_library.proxy import ArtifactKind
from griptape_nodes_library.utils.ffmpeg_utils import (
    ColorDetails,
    Dimensions,
    FileDetails,
    FrameDetails,
    VideoMetadata,
)
from griptape_nodes_library.video.topaz_hyperion import (
    BIT_DEPTH_CONTROLS,
    BIT_DEPTH_MODEL,
    HDR_MODEL,
    OUTPUT_ENCODINGS,
    OutputFormat,
    TopazHyperion,
)
from griptape_nodes_library.video.topaz_video_base import TopazVideoBase
from griptape_nodes_library.video.topaz_video_upscale import TopazVideoUpscale

PUBLIC_URL = "https://acct.blob.core.windows.net/bucket/clip.mp4?sig=abc"


def _metadata(*, width: int = 1920, height: int = 1080, nb_frames: int = 300) -> VideoMetadata:
    return VideoMetadata(
        file_details=FileDetails(
            codec_name="h264", codec_type="video", optional_duration=10.0, optional_file_size=1234
        ),
        dimensions=Dimensions(
            width=width, height=height, aspect_ratio_decimal=width / height, aspect_ratio_string="16:9"
        ),
        color_details=ColorDetails(),
        frame_details=FrameDetails(
            r_frame_rate="30/1",
            avg_frame_rate="30/1",
            time_base="1/30000",
            frame_rate=30.0,
            optional_nb_frames=nb_frames,
        ),
    )


def _node(model: str = HDR_MODEL) -> TopazHyperion:
    node = TopazHyperion(name="TopazHyperion")
    node.set_parameter_value("model", model)
    return node


def _hidden(node: TopazHyperion, name: str) -> bool:
    param = node.get_parameter_by_name(name)
    assert param is not None
    return param.ui_options.get("hide") is True


async def _build(monkeypatch: pytest.MonkeyPatch, node: TopazHyperion, metadata: VideoMetadata | None = None) -> dict:
    probed = metadata or _metadata()
    node.set_parameter_value("video", "{inputs}/clip.mp4")
    monkeypatch.setattr(TopazHyperion, "_probe_source", lambda self, video_input: probed)  # noqa: ARG005
    monkeypatch.setattr(node._public_video_url_parameter, "get_public_url_for_parameter", lambda: PUBLIC_URL)
    return await node._build_payload()


@pytest.mark.parametrize("model", [HDR_MODEL, BIT_DEPTH_MODEL])
def test_the_selected_model_is_the_proxy_route(model: str) -> None:
    assert _node(model)._get_api_model_id() == model


def test_a_fresh_node_converts_to_hdr() -> None:
    assert TopazHyperion(name="TopazHyperion")._get_api_model_id() == HDR_MODEL


# -- payload -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_hdr_payload_has_no_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = await _build(monkeypatch, _node())

    assert payload == {
        "source": {
            "container": "mp4",
            "frameCount": 300,
            "frameRate": 30.0,
            "resolution": {"width": 1920, "height": 1080},
            "duration": 10.0,
            "size": 1234,
            "external": {"provider": "web-url", "presignedUrl": PUBLIC_URL},
        },
        "output": {
            "resolution": {"width": 1920, "height": 1080},
            "videoEncoder": "H265",
            "container": "mp4",
        },
    }


@pytest.mark.asyncio
async def test_bit_depth_sends_topazs_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = await _build(monkeypatch, _node(BIT_DEPTH_MODEL))

    assert payload["filters"] == [
        {
            "quant_strength": 0.5,
            "noise_strength": 0.0,
            "compression_strength": 0.5,
            "max_value_increase": 0.0,
            "min_value_decrease": 0.0,
        }
    ]


@pytest.mark.asyncio
async def test_bit_depth_sends_edited_controls_as_decimals(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node(BIT_DEPTH_MODEL)
    node.set_parameter_value("quant_strength", 1)
    node.set_parameter_value("max_value_increase", 0.25)

    (controls,) = (await _build(monkeypatch, node))["filters"]

    assert controls["quant_strength"] == 1.0
    assert isinstance(controls["quant_strength"], float)
    assert controls["max_value_increase"] == 0.25


@pytest.mark.parametrize(
    ("output_format", "expected"),
    [
        (OutputFormat.H265, {"videoEncoder": "H265", "container": "mp4"}),
        (OutputFormat.PRORES_422_HQ, {"videoEncoder": "ProRes", "videoProfile": "422 HQ", "container": "mov"}),
        (OutputFormat.PRORES_4444_XQ, {"videoEncoder": "ProRes", "videoProfile": "4444 XQ", "container": "mov"}),
    ],
)
@pytest.mark.asyncio
async def test_output_format_sets_encoder_profile_and_container(
    monkeypatch: pytest.MonkeyPatch, output_format: OutputFormat, expected: dict[str, str]
) -> None:
    node = _node()
    node.set_parameter_value("output_format", output_format.value)

    output = (await _build(monkeypatch, node))["output"]

    assert {k: v for k, v in output.items() if k != "resolution"} == expected


@pytest.mark.asyncio
async def test_output_size_is_the_source_size(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = await _build(monkeypatch, _node(), _metadata(width=1080, height=1920))

    assert payload["output"]["resolution"] == {"width": 1080, "height": 1920}


@pytest.mark.asyncio
async def test_a_video_is_required() -> None:
    with pytest.raises(ValueError, match="Connect a video to 'input video'"):
        await _node()._build_payload()


def test_every_format_has_an_encoding() -> None:
    assert set(OUTPUT_ENCODINGS) == set(OutputFormat)


# -- UI reactions ------------------------------------------------------------


def test_bit_depth_controls_show_for_bit_depth_only() -> None:
    node = TopazHyperion(name="TopazHyperion")
    for name in BIT_DEPTH_CONTROLS:
        assert _hidden(node, name), name

    node.set_parameter_value("model", BIT_DEPTH_MODEL)
    for name in BIT_DEPTH_CONTROLS:
        assert not _hidden(node, name), name

    node.set_parameter_value("model", HDR_MODEL)
    for name in BIT_DEPTH_CONTROLS:
        assert _hidden(node, name), name


def test_loading_a_bit_depth_workflow_shows_its_controls() -> None:
    node = TopazHyperion(name="TopazHyperion")
    node.set_parameter_value("model", BIT_DEPTH_MODEL, initial_setup=True)

    for name in BIT_DEPTH_CONTROLS:
        assert not _hidden(node, name), name


def test_the_default_filename_follows_the_container() -> None:
    node = _node()
    assert node.get_parameter_value("output_file") == "topaz_hyperion.mp4"

    node.set_parameter_value("output_format", OutputFormat.PRORES_422_HQ.value)
    assert node.get_parameter_value("output_file") == "topaz_hyperion.mov"

    node.set_parameter_value("output_format", OutputFormat.H265.value)
    assert node.get_parameter_value("output_file") == "topaz_hyperion.mp4"


def test_a_typed_filename_is_left_alone() -> None:
    node = _node()
    node.set_parameter_value("output_file", "shot_010.mp4")
    node.set_parameter_value("output_format", OutputFormat.PRORES_4444_XQ.value)

    assert node.get_parameter_value("output_file") == "shot_010.mp4"


# -- result ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_parse_result_saves_the_hosted_video(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    async def fake_save(self, generation_id, output_param, _factory, **kwargs) -> bool:  # noqa: ARG001
        captured.update(generation_id=generation_id, output_param=output_param, kind=kwargs.get("kind"))
        return True

    monkeypatch.setattr(TopazHyperion, "_save_generated_media", fake_save)

    await _node()._parse_result({}, "gen-1")

    assert captured == {"generation_id": "gen-1", "output_param": "video_output", "kind": ArtifactKind.VIDEO}


@pytest.mark.parametrize("node_class", [TopazHyperion, TopazVideoUpscale])
def test_topaz_results_are_streamed_to_disk(node_class: type[TopazVideoBase]) -> None:
    assert node_class.STREAMS_HOSTED_OUTPUT is True


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"download": {"url": "https://topaz/out.mov"}}, [(ArtifactKind.VIDEO, "https://topaz/out.mov")]),
        ({"download": {}}, []),
        ({"status": "complete"}, []),
    ],
)
def test_topazs_own_link_is_the_fallback_for_an_unhosted_result(result: dict, expected: list) -> None:
    assert _node()._direct_download_result_urls(result) == expected
