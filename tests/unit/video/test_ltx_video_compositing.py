"""LTX Video Compositing: model id, payload (optional prompt), input validation and frame caps."""

from __future__ import annotations

import threading
from unittest import mock

import pytest
from griptape.artifacts import video_url_artifact
from griptape_nodes.exe_types import core_types

from griptape_nodes_library.video import ltx_video_compositing, ltx_video_vfx_base

PUBLIC_URL = "https://storage.example.com/bucket/video.mp4?sig=abc"


def _probe(
    width: int = 1920, height: int = 1080, frames: int = 240, duration: float = 10.0, fps: float = 24.0
) -> ltx_video_vfx_base.VideoProbe:
    return ltx_video_vfx_base.VideoProbe(width, height, frames, duration, fps)


@pytest.fixture
def node(monkeypatch: pytest.MonkeyPatch) -> ltx_video_compositing.LTXVideoCompositing:
    compositing = ltx_video_compositing.LTXVideoCompositing(name="Compositing")
    compositing.set_parameter_value("video", video_url_artifact.VideoUrlArtifact("https://example.com/in.mp4"))
    monkeypatch.setattr(compositing, "_probe_video", lambda _url: _probe())
    monkeypatch.setattr(compositing, "_upload_video_to_public_url", mock.AsyncMock(return_value=PUBLIC_URL))
    return compositing


# --- model and payload ------------------------------------------------------------------------


def test_api_model_id_is_the_compositing_endpoint(node: ltx_video_compositing.LTXVideoCompositing) -> None:
    assert node._get_api_model_id() == "ltx:video-compositing"


@pytest.mark.asyncio
async def test_payload_omits_the_prompt_when_empty(node: ltx_video_compositing.LTXVideoCompositing) -> None:
    assert await node._build_payload() == {"video_uri": PUBLIC_URL}


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", ["", "   \n"])
async def test_payload_omits_a_blank_prompt(node: ltx_video_compositing.LTXVideoCompositing, prompt: str) -> None:
    node.set_parameter_value("prompt", prompt)

    assert "prompt" not in await node._build_payload()


@pytest.mark.asyncio
async def test_payload_includes_a_prompt_when_given(node: ltx_video_compositing.LTXVideoCompositing) -> None:
    node.set_parameter_value("prompt", "  Warm evening light, soft shadow under the dog.  ")

    assert await node._build_payload() == {
        "video_uri": PUBLIC_URL,
        "prompt": "Warm evening light, soft shadow under the dog.",
    }


def test_the_prompt_is_described_as_the_added_element(node: ltx_video_compositing.LTXVideoCompositing) -> None:
    prompt = node.get_parameter_by_name("prompt")

    assert prompt is not None
    assert "element you added" in prompt.tooltip
    assert "element you added" in prompt.ui_options["placeholder_text"]


# --- input validation -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_requires_a_video(node: ltx_video_compositing.LTXVideoCompositing) -> None:
    node.set_parameter_value("video", None)

    with pytest.raises(core_types.NodeError, match="Connect a video to 'input video'"):
        await node._build_payload()


@pytest.mark.asyncio
@pytest.mark.parametrize("fps", [19.0, 61.0])
async def test_rejects_frame_rate_outside_20_to_60(
    node: ltx_video_compositing.LTXVideoCompositing, monkeypatch: pytest.MonkeyPatch, fps: float
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: _probe(fps=fps))

    with pytest.raises(core_types.NodeError, match="20-60 fps"):
        await node._build_payload()


@pytest.mark.asyncio
@pytest.mark.parametrize("fps", [20.0, 29.97, 60.0])
async def test_accepts_frame_rates_within_the_range(
    node: ltx_video_compositing.LTXVideoCompositing, monkeypatch: pytest.MonkeyPatch, fps: float
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: _probe(fps=fps, frames=100, duration=3.0))

    assert (await node._build_payload())["video_uri"] == PUBLIC_URL


@pytest.mark.asyncio
async def test_rejects_video_over_20_seconds(
    node: ltx_video_compositing.LTXVideoCompositing, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: _probe(width=1280, height=720, frames=500, duration=20.5))

    with pytest.raises(core_types.NodeError, match="up to 20s"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_accepts_duration_within_tolerance(
    node: ltx_video_compositing.LTXVideoCompositing, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: _probe(width=1280, height=720, frames=480, duration=20.02))

    assert (await node._build_payload())["video_uri"] == PUBLIC_URL


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(447, 300), (3841, 1080)])
async def test_rejects_long_side_out_of_range(
    node: ltx_video_compositing.LTXVideoCompositing, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int]
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: _probe(*size, frames=50, duration=2.0))

    with pytest.raises(core_types.NodeError, match="long side"):
        await node._build_payload()


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(1920, 255), (3840, 2177), (255, 1920), (2177, 3840)])
async def test_rejects_short_side_out_of_range(
    node: ltx_video_compositing.LTXVideoCompositing, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int]
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: _probe(*size, frames=50, duration=2.0))

    with pytest.raises(core_types.NodeError, match="short side"):
        await node._build_payload()


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(448, 256), (3840, 2176), (256, 448), (2176, 3840)])
async def test_accepts_sides_at_the_limits(
    node: ltx_video_compositing.LTXVideoCompositing, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int]
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: _probe(*size, frames=50, duration=2.0))

    assert (await node._build_payload())["video_uri"] == PUBLIC_URL


@pytest.mark.asyncio
async def test_rejects_video_over_its_frame_cap(
    node: ltx_video_compositing.LTXVideoCompositing, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: _probe(1920, 1080, frames=762, duration=15.0, fps=50.0))

    with pytest.raises(core_types.NodeError, match="up to 761"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_skips_validation_when_probe_fails(
    node: ltx_video_compositing.LTXVideoCompositing, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: None)

    assert (await node._build_payload())["video_uri"] == PUBLIC_URL


@pytest.mark.asyncio
async def test_probe_runs_off_the_event_loop(
    node: ltx_video_compositing.LTXVideoCompositing, monkeypatch: pytest.MonkeyPatch
) -> None:
    threads: list[int] = []

    def probe(_url: str) -> ltx_video_vfx_base.VideoProbe:
        threads.append(threading.get_ident())
        return _probe()

    monkeypatch.setattr(node, "_probe_video", probe)

    await node._build_payload()

    assert threads
    assert threads[0] != threading.get_ident()


# --- video format, frame rate and size --------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("codec", ["prores", "vp9", "av1"])
async def test_rejects_codecs_other_than_h264_and_h265(
    node: ltx_video_compositing.LTXVideoCompositing, monkeypatch: pytest.MonkeyPatch, codec: str
) -> None:
    monkeypatch.setattr(
        node, "_probe_video", lambda _url: ltx_video_vfx_base.VideoProbe(1920, 1080, 240, 10.0, 24.0, codec_name=codec)
    )

    with pytest.raises(core_types.NodeError, match="Convert it to H.264 MP4"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_accepts_h265_in_a_matroska_file(
    node: ltx_video_compositing.LTXVideoCompositing, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        node,
        "_probe_video",
        lambda _url: ltx_video_vfx_base.VideoProbe(
            1920, 1080, 240, 10.0, 24.0, codec_name="hevc", format_name="matroska,webm"
        ),
    )

    assert (await node._build_payload())["video_uri"] == PUBLIC_URL


@pytest.mark.asyncio
async def test_a_variable_frame_rate_video_is_sent_with_a_warning(
    node: ltx_video_compositing.LTXVideoCompositing, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        node,
        "_probe_video",
        lambda _url: ltx_video_vfx_base.VideoProbe(1920, 1080, 240, 10.0, 24.0, variable_frame_rate=True),
    )
    node.status_component = mock.MagicMock()

    assert (await node._build_payload())["video_uri"] == PUBLIC_URL

    message = node.status_component.clear_execution_status.call_args.kwargs["initial_message"]
    assert "variable frame rate" in message


@pytest.mark.asyncio
async def test_video_file_size_limit_is_100_mb(
    node: ltx_video_compositing.LTXVideoCompositing, monkeypatch: pytest.MonkeyPatch
) -> None:
    limit = 100 * 1024 * 1024
    monkeypatch.setattr(
        node, "_probe_video", lambda _url: ltx_video_vfx_base.VideoProbe(1920, 1080, 240, 10.0, 24.0, size_bytes=limit)
    )
    assert (await node._build_payload())["video_uri"] == PUBLIC_URL

    monkeypatch.setattr(
        node,
        "_probe_video",
        lambda _url: ltx_video_vfx_base.VideoProbe(1920, 1080, 240, 10.0, 24.0, size_bytes=limit + 1),
    )
    with pytest.raises(core_types.NodeError, match="over the 100 MB limit"):
        await node._build_payload()


# --- frame caps -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("width", "height", "cap"),
    [
        (1280, 720, 1689),
        (720, 1280, 1689),
        (1920, 1080, 761),
        (2560, 1440, 417),
        (3840, 2160, 185),
        # Smaller than the smallest listed size: that size's cap.
        (640, 360, 1689),
        # Between listed sizes: the cap of the next size up.
        (1600, 900, 761),
        (2200, 1240, 417),
        # More pixels than the largest listed size: the largest size's cap.
        (3840, 2176, 185),
    ],
)
def test_max_frames_for_size(width: int, height: int, cap: int) -> None:
    assert ltx_video_compositing.max_frames_for_size(width, height) == cap


# --- readings that disagree, and limits on estimates -----------------------------------------------


@pytest.mark.asyncio
async def test_a_60_fps_clip_with_a_1_100_time_base_is_sent_with_a_warning(
    node: ltx_video_compositing.LTXVideoCompositing, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed = ltx_video_vfx_base.VideoProbe(
        1920, 1080, 120, 2.0, 100.0, variable_frame_rate=True, frame_timing_uncertain=True, average_frame_rate=60.0
    )
    monkeypatch.setattr(node, "_probe_video", lambda _url: probed)
    node.status_component = mock.MagicMock()

    assert (await node._build_payload())["video_uri"] == PUBLIC_URL

    assert "variable frame rate" in "\n".join(node._run_warnings)


@pytest.mark.asyncio
async def test_a_duration_that_is_only_an_estimate_is_sent_with_a_warning(
    node: ltx_video_compositing.LTXVideoCompositing, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed = ltx_video_vfx_base.VideoProbe(1280, 720, 600, 25.0, 24.0, duration_exact=False, frames_exact=False)
    monkeypatch.setattr(node, "_probe_video", lambda _url: probed)
    node.status_component = mock.MagicMock()

    assert (await node._build_payload())["video_uri"] == PUBLIC_URL

    assert "about 25.0s long" in "\n".join(node._run_warnings)
