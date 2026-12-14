"""LTX Layout to Render: model id, payload, look image, keyframes and input limits."""

from __future__ import annotations

import base64
import io
from unittest import mock

import pytest
from griptape import artifacts
from griptape.artifacts import video_url_artifact
from griptape_nodes.exe_types import core_types
from PIL import Image

from griptape_nodes_library.video import ltx_video_layout_to_render, ltx_video_vfx_base

PUBLIC_VIDEO = "https://storage.example.com/bucket/layout.mp4?sig=abc"
LOOK = "https://cdn.example.com/look.png"
IMAGE_0 = "https://cdn.example.com/frame-0.png"
IMAGE_1 = "https://cdn.example.com/frame-1.png"
PROMPT = "A bicycle rolls down a cobblestone street in warm evening light."


def _probe(
    width: int = 1920, height: int = 1080, frames: int = 120, duration: float = 5.0, fps: float = 24.0
) -> ltx_video_vfx_base.VideoProbe:
    return ltx_video_vfx_base.VideoProbe(width, height, frames, duration, fps)


def _real_png_uri(width: int, height: int) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "red").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


@pytest.fixture
def node(monkeypatch: pytest.MonkeyPatch) -> ltx_video_layout_to_render.LTXVideoLayoutToRender:
    layout = ltx_video_layout_to_render.LTXVideoLayoutToRender(name="LayoutToRender")
    layout.set_parameter_value("video", video_url_artifact.VideoUrlArtifact("https://example.com/layout.mp4"))
    layout.set_parameter_value("look_image", artifacts.ImageUrlArtifact(LOOK))
    layout.set_parameter_value("prompt", PROMPT)
    monkeypatch.setattr(layout, "_probe_video", lambda _url: _probe())
    monkeypatch.setattr(layout, "_upload_video_to_public_url", mock.AsyncMock(return_value=PUBLIC_VIDEO))
    return layout


Node = ltx_video_layout_to_render.LTXVideoLayoutToRender


# --- model and payload ------------------------------------------------------------------------


def test_api_model_id_is_the_layout_to_render_endpoint(node: Node) -> None:
    assert node._get_api_model_id() == "ltx:video-layout-to-render"


@pytest.mark.asyncio
async def test_payload_without_keyframes(node: Node) -> None:
    assert await node._build_payload() == {"video_uri": PUBLIC_VIDEO, "look_uri": LOOK, "prompt": PROMPT}


@pytest.mark.asyncio
async def test_keyframes_keep_their_pairing_and_send_strength_only_when_set(node: Node) -> None:
    node.set_parameter_value(
        "keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0), artifacts.ImageUrlArtifact(IMAGE_1)]
    )
    node.set_parameter_value("keyframe_times", [3.0, 0.5])
    node.set_parameter_value("keyframe_strengths", [0.6])

    payload = await node._build_payload()

    assert payload["keyframes"] == [
        {"image_uri": IMAGE_0, "time": 3.0, "strength": 0.6},
        {"image_uri": IMAGE_1, "time": 0.5},
    ]


@pytest.mark.asyncio
async def test_a_single_keyframe_without_a_time_is_at_zero(node: Node) -> None:
    node.set_parameter_value("keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0)])

    payload = await node._build_payload()

    assert payload["keyframes"] == [{"image_uri": IMAGE_0, "time": 0.0}]


@pytest.mark.asyncio
async def test_the_look_image_is_required(node: Node) -> None:
    node.set_parameter_value("look_image", None)

    with pytest.raises(core_types.NodeError, match="look image"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_the_prompt_is_required(node: Node) -> None:
    node.set_parameter_value("prompt", "   ")

    with pytest.raises(core_types.NodeError, match="Enter a 'prompt'"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_the_look_image_need_not_match_the_videos_aspect_ratio(
    node: Node, monkeypatch: pytest.MonkeyPatch
) -> None:
    square = _real_png_uri(1024, 1024)
    node.set_parameter_value("look_image", "{outputs}/look.png")
    monkeypatch.setattr(node, "_upload_image_to_public_url", mock.AsyncMock(return_value=None))
    monkeypatch.setattr(ltx_video_vfx_base.media, "prepare_media_data_uri", mock.AsyncMock(return_value=square))

    payload = await node._build_payload()

    assert payload["look_uri"] == square


@pytest.mark.asyncio
async def test_a_keyframe_must_match_the_videos_aspect_ratio(node: Node, monkeypatch: pytest.MonkeyPatch) -> None:
    node.set_parameter_value("keyframe_images", ["{outputs}/frame.png"])
    monkeypatch.setattr(node, "_upload_image_to_public_url", mock.AsyncMock(return_value=None))
    monkeypatch.setattr(
        ltx_video_vfx_base.media, "prepare_media_data_uri", mock.AsyncMock(return_value=_real_png_uri(1080, 1080))
    )

    with pytest.raises(core_types.NodeError, match="keyframe image 1' is 1080x1080.*source video is 1920x1080"):
        await node._build_payload()


# --- keyframe validation ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_at_most_three_keyframes(node: Node) -> None:
    node.set_parameter_value("keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0)] * 4)
    node.set_parameter_value("keyframe_times", [0.0, 1.0, 2.0, 3.0])

    with pytest.raises(core_types.NodeError, match="Layout to Render takes up to 3 keyframe images; you connected 4"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_times_without_images_are_an_error(node: Node) -> None:
    node.set_parameter_value("keyframe_times", [1.0])

    with pytest.raises(core_types.NodeError, match="has times set but 'keyframe images' has no images"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_a_keyframe_time_past_the_longest_clip_is_rejected(node: Node) -> None:
    node.set_parameter_value("keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0)])
    node.set_parameter_value("keyframe_times", [19.3])

    with pytest.raises(core_types.NodeError, match="between 0 and 19.25 seconds"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_two_keyframes_on_one_frame_are_rejected(node: Node) -> None:
    node.set_parameter_value(
        "keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0), artifacts.ImageUrlArtifact(IMAGE_1)]
    )
    node.set_parameter_value("keyframe_times", [1.0, 1.01])

    with pytest.raises(core_types.NodeError, match="same frame"):
        await node._build_payload()


@pytest.mark.asyncio
@pytest.mark.parametrize("strength", ["strong", -0.5, float("inf")])
async def test_a_strength_must_be_a_number_of_zero_or_more(node: Node, strength: object) -> None:
    node.set_parameter_value("keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0)])
    node.set_parameter_value("keyframe_strengths", [strength])

    with pytest.raises(core_types.NodeError, match="Row 1 of 'keyframe strengths'"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_more_strengths_than_keyframes_are_an_error(node: Node) -> None:
    node.set_parameter_value("keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0)])
    node.set_parameter_value("keyframe_strengths", [1.0, 0.5])

    with pytest.raises(core_types.NodeError, match="2 row"):
        await node._build_payload()


# --- input limits -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("probe", "match"),
    [
        (_probe(fps=19.0), "frame rate|fps"),
        (_probe(fps=61.0), "frame rate|fps"),
        (_probe(width=1921, height=1080), "long side of at most 1920"),
        (_probe(width=910, height=511), "short side of at least 512"),
    ],
)
@pytest.mark.asyncio
async def test_inputs_outside_the_limits_are_rejected(
    node: Node, monkeypatch: pytest.MonkeyPatch, probe: ltx_video_vfx_base.VideoProbe, match: str
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: probe)

    with pytest.raises(core_types.NodeError, match=match):
        await node._build_payload()


@pytest.mark.parametrize("probe", [_probe(width=1920, height=1920), _probe(width=912, height=512), _probe(fps=60.0)])
@pytest.mark.asyncio
async def test_inputs_at_the_limits_are_accepted(
    node: Node, monkeypatch: pytest.MonkeyPatch, probe: ltx_video_vfx_base.VideoProbe
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: probe)

    assert (await node._build_payload())["video_uri"] == PUBLIC_VIDEO


def test_the_frame_cap_is_checked_against_an_exact_count(node: Node) -> None:
    node._check_limits(_probe(frames=385, duration=385 / 24))
    with pytest.raises(core_types.NodeError, match="386 frames.*up to 385"):
        node._check_limits(_probe(frames=386, duration=386 / 24))


@pytest.mark.asyncio
async def test_blank_strength_rows_past_the_keyframes_are_ignored(node: Node) -> None:
    node.set_parameter_value("keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0)])
    node.set_parameter_value("keyframe_strengths", [0.5, []])

    payload = await node._build_payload()

    assert payload["keyframes"] == [{"image_uri": IMAGE_0, "time": 0.0, "strength": 0.5}]
