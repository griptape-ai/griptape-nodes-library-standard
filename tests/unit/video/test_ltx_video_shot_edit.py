"""LTX Shot Edit: model id, payload, keyframe pairing and validation, and input limits."""

from __future__ import annotations

import base64
import io
from typing import Any
from unittest import mock

import pytest
from griptape import artifacts
from griptape.artifacts import video_url_artifact
from griptape_nodes.exe_types import core_types
from PIL import Image

from griptape_nodes_library.utils import ffmpeg_utils
from griptape_nodes_library.video import ltx_video_shot_edit, ltx_video_vfx_base

KEYFRAME_IMAGES = "keyframe_images"
KEYFRAME_TIMES = "keyframe_times"
PNG_DATA_URI = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 48).decode()
PUBLIC_VIDEO = "https://storage.example.com/bucket/shot.mp4?sig=abc"
IMAGE_0 = "https://cdn.example.com/edit-0.png"
IMAGE_1 = "https://cdn.example.com/edit-1.png"


def _probe(
    width: int = 1920, height: int = 1080, frames: int = 120, duration: float = 5.0, fps: float = 24.0
) -> ltx_video_vfx_base.VideoProbe:
    return ltx_video_vfx_base.VideoProbe(width, height, frames, duration, fps)


@pytest.fixture
def node(monkeypatch: pytest.MonkeyPatch) -> ltx_video_shot_edit.LTXVideoShotEdit:
    shot_edit = ltx_video_shot_edit.LTXVideoShotEdit(name="ShotEdit")
    shot_edit.set_parameter_value("video", video_url_artifact.VideoUrlArtifact("https://example.com/shot.mp4"))
    shot_edit.set_parameter_value("keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0)])
    shot_edit.set_parameter_value("prompt", "Change the jacket from blue to red.")
    monkeypatch.setattr(shot_edit, "_probe_video", lambda _url: _probe())
    monkeypatch.setattr(shot_edit, "_upload_video_to_public_url", mock.AsyncMock(return_value=PUBLIC_VIDEO))
    return shot_edit


# --- model and payload ------------------------------------------------------------------------


def test_api_model_id_is_the_shot_edit_endpoint(node: ltx_video_shot_edit.LTXVideoShotEdit) -> None:
    assert node._get_api_model_id() == "ltx:video-shot-edit"


def test_effect_strength_defaults_to_one(node: ltx_video_shot_edit.LTXVideoShotEdit) -> None:
    assert node.get_parameter_value("effect_strength") == 1.0


@pytest.mark.asyncio
async def test_single_image_without_a_time_is_a_keyframe_at_zero(node: ltx_video_shot_edit.LTXVideoShotEdit) -> None:
    assert await node._build_payload() == {
        "video_uri": PUBLIC_VIDEO,
        "keyframes": [{"image_uri": IMAGE_0, "time": 0.0}],
        "prompt": "Change the jacket from blue to red.",
        "effect_strength": 1.0,
    }


@pytest.mark.asyncio
async def test_multiple_keyframes_keep_their_pairing_and_order(node: ltx_video_shot_edit.LTXVideoShotEdit) -> None:
    node.set_parameter_value(
        "keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0), artifacts.ImageUrlArtifact(IMAGE_1)]
    )
    node.set_parameter_value("keyframe_times", [0.0, 2.5])
    node.set_parameter_value("effect_strength", 0.6)

    payload = await node._build_payload()

    assert payload["keyframes"] == [{"image_uri": IMAGE_0, "time": 0.0}, {"image_uri": IMAGE_1, "time": 2.5}]
    assert payload["effect_strength"] == 0.6


@pytest.mark.asyncio
async def test_keyframes_need_not_be_in_time_order(node: ltx_video_shot_edit.LTXVideoShotEdit) -> None:
    node.set_parameter_value(
        "keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0), artifacts.ImageUrlArtifact(IMAGE_1)]
    )
    node.set_parameter_value("keyframe_times", [3.0, 1.0])

    payload = await node._build_payload()

    assert [frame["time"] for frame in payload["keyframes"]] == [3.0, 1.0]


@pytest.mark.asyncio
async def test_local_keyframe_image_is_sent_as_a_data_uri(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    node.set_parameter_value("keyframe_images", ["{outputs}/edit.png"])
    monkeypatch.setattr(node, "_upload_image_to_public_url", mock.AsyncMock(return_value=None))
    monkeypatch.setattr(ltx_video_vfx_base.media, "prepare_media_data_uri", mock.AsyncMock(return_value=PNG_DATA_URI))

    payload = await node._build_payload()

    assert payload["keyframes"] == [{"image_uri": PNG_DATA_URI, "time": 0.0}]


@pytest.mark.asyncio
async def test_a_keyframe_image_in_another_format_is_rejected(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    node.set_parameter_value("keyframe_images", ["{outputs}/edit.gif"])
    gif = "data:image/gif;base64," + base64.b64encode(b"GIF89a" + b"\x00" * 48).decode()
    monkeypatch.setattr(ltx_video_vfx_base.media, "prepare_media_data_uri", mock.AsyncMock(return_value=gif))

    with pytest.raises(core_types.NodeError, match="isn't a PNG, JPEG or WEBP file"):
        await node._build_payload()


def _real_png_uri(width: int, height: int) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "red").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


@pytest.mark.asyncio
async def test_a_keyframe_image_must_match_the_videos_aspect_ratio(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fixture's probe is 1920x1080.
    node.set_parameter_value("keyframe_images", ["{outputs}/edit.png"])
    monkeypatch.setattr(node, "_upload_image_to_public_url", mock.AsyncMock(return_value=None))
    monkeypatch.setattr(
        ltx_video_vfx_base.media, "prepare_media_data_uri", mock.AsyncMock(return_value=_real_png_uri(1080, 1080))
    )

    with pytest.raises(core_types.NodeError, match="keyframe image 1' is 1080x1080.*source video is 1920x1080"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_a_keyframe_image_with_the_videos_aspect_ratio_is_sent(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    node.set_parameter_value("keyframe_images", ["{outputs}/edit.png"])
    uri = _real_png_uri(960, 540)
    monkeypatch.setattr(node, "_upload_image_to_public_url", mock.AsyncMock(return_value=None))
    monkeypatch.setattr(ltx_video_vfx_base.media, "prepare_media_data_uri", mock.AsyncMock(return_value=uri))

    assert (await node._build_payload())["keyframes"][0]["image_uri"] == uri


@pytest.mark.asyncio
async def test_the_aspect_check_uses_the_displayed_orientation_of_a_rotated_video(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The probe reports sizes already turned upright, so a portrait video is 1080x1920.
    monkeypatch.setattr(node, "_probe_video", lambda _url: _probe(width=1080, height=1920))
    node.set_parameter_value("keyframe_images", ["{outputs}/edit.png"])
    uri = _real_png_uri(540, 960)
    monkeypatch.setattr(node, "_upload_image_to_public_url", mock.AsyncMock(return_value=None))
    monkeypatch.setattr(ltx_video_vfx_base.media, "prepare_media_data_uri", mock.AsyncMock(return_value=uri))

    assert (await node._build_payload())["keyframes"][0]["image_uri"] == uri


@pytest.mark.asyncio
async def test_the_aspect_check_is_skipped_when_the_video_could_not_be_probed(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: None)
    node.set_parameter_value("keyframe_images", ["{outputs}/edit.png"])
    uri = _real_png_uri(1080, 1080)
    monkeypatch.setattr(node, "_upload_image_to_public_url", mock.AsyncMock(return_value=None))
    monkeypatch.setattr(ltx_video_vfx_base.media, "prepare_media_data_uri", mock.AsyncMock(return_value=uri))

    assert (await node._build_payload())["keyframes"][0]["image_uri"] == uri


@pytest.mark.asyncio
async def test_a_keyframe_url_with_another_image_extension_is_rejected(
    node: ltx_video_shot_edit.LTXVideoShotEdit,
) -> None:
    node.set_parameter_value("keyframe_images", [artifacts.ImageUrlArtifact("https://cdn.example.com/edit.bmp")])

    with pytest.raises(core_types.NodeError, match="'.bmp' file"):
        await node._build_payload()


# --- required inputs --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_requires_a_video(node: ltx_video_shot_edit.LTXVideoShotEdit) -> None:
    node.set_parameter_value("video", None)

    with pytest.raises(core_types.NodeError, match="Connect a video to 'input video'"):
        await node._build_payload()


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", [None, "", "   "])
async def test_requires_a_prompt(node: ltx_video_shot_edit.LTXVideoShotEdit, prompt: str | None) -> None:
    node.set_parameter_value("prompt", prompt)

    with pytest.raises(core_types.NodeError, match="Enter a 'prompt'"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_requires_at_least_one_keyframe_image(node: ltx_video_shot_edit.LTXVideoShotEdit) -> None:
    node.set_parameter_value("keyframe_images", [])

    with pytest.raises(core_types.NodeError, match="at least one edited image"):
        await node._build_payload()


@pytest.mark.asyncio
@pytest.mark.parametrize("strength", [-0.5, float("inf"), float("nan")])
async def test_rejects_an_invalid_effect_strength(node: ltx_video_shot_edit.LTXVideoShotEdit, strength: float) -> None:
    node.parameter_values["effect_strength"] = strength

    with pytest.raises(core_types.NodeError, match="'effect_strength' must be 0 or more"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_effect_strength_of_zero_is_sent(node: ltx_video_shot_edit.LTXVideoShotEdit) -> None:
    node.set_parameter_value("effect_strength", 0.0)

    assert (await node._build_payload())["effect_strength"] == 0.0


@pytest.mark.asyncio
async def test_nothing_is_uploaded_when_an_input_is_invalid(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload = mock.AsyncMock(return_value=PUBLIC_VIDEO)
    monkeypatch.setattr(node, "_upload_video_to_public_url", upload)
    node.set_parameter_value(
        "keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0), artifacts.ImageUrlArtifact(IMAGE_1)]
    )
    node.set_parameter_value("keyframe_times", [0.0])

    with pytest.raises(core_types.NodeError):
        await node._build_payload()

    upload.assert_not_called()


# --- keyframe pairing -------------------------------------------------------------------------


def test_pairing_defaults_a_lone_image_to_time_zero() -> None:
    assert ltx_video_shot_edit.pair_keyframes([IMAGE_0], []) == [(IMAGE_0, 0.0)]
    assert ltx_video_shot_edit.pair_keyframes([IMAGE_0], None) == [(IMAGE_0, 0.0)]


def test_pairing_does_not_default_the_times_of_several_images() -> None:
    with pytest.raises(core_types.NodeError, match="has 2 image\\(s\\) but 'keyframe times' has 0 time\\(s\\)"):
        ltx_video_shot_edit.pair_keyframes([IMAGE_0, IMAGE_1], [])


@pytest.mark.parametrize(
    ("images", "times"),
    [
        ([IMAGE_0, IMAGE_1], [0.0]),
        ([IMAGE_0], [0.0, 1.0]),
    ],
)
def test_pairing_rejects_lists_of_different_lengths(images: list[str], times: list[float]) -> None:
    with pytest.raises(core_types.NodeError, match="Give each edited image its own time"):
        ltx_video_shot_edit.pair_keyframes(images, times)


def test_pairing_accepts_three_keyframes() -> None:
    images = [IMAGE_0, IMAGE_1, "https://cdn.example.com/edit-2.png"]

    assert ltx_video_shot_edit.pair_keyframes(images, [0.0, 1.0, 2.0]) == [
        (images[0], 0.0),
        (images[1], 1.0),
        (images[2], 2.0),
    ]


def test_pairing_rejects_more_than_three_keyframes() -> None:
    images = [f"https://cdn.example.com/edit-{index}.png" for index in range(4)]

    with pytest.raises(core_types.NodeError, match="Shot Edit takes up to 3 edited stills; you connected 4."):
        ltx_video_shot_edit.pair_keyframes(images, [0.0, 1.0, 2.0, 3.0])


def test_the_keyframe_limit_is_reported_before_a_mismatch_in_times() -> None:
    images = [f"https://cdn.example.com/edit-{index}.png" for index in range(5)]

    with pytest.raises(core_types.NodeError, match="you connected 5"):
        ltx_video_shot_edit.pair_keyframes(images, [])


def test_pairing_rejects_an_empty_image_row() -> None:
    with pytest.raises(core_types.NodeError, match="Keyframe 2 has no image"):
        ltx_video_shot_edit.pair_keyframes([IMAGE_0, None], [0.0, 1.0])


def test_pairing_rejects_an_empty_time_row() -> None:
    with pytest.raises(core_types.NodeError, match="Keyframe 2 has no time"):
        ltx_video_shot_edit.pair_keyframes([IMAGE_0, IMAGE_1], [0.0, None])


@pytest.mark.parametrize("bad", [-1.0, float("inf"), float("nan"), 12.06, 13.0, 1e308, "1e308", "1e999"])
def test_pairing_rejects_times_that_are_not_finite_and_within_the_proxys_bounds(bad: Any) -> None:
    with pytest.raises(core_types.NodeError, match="keyframe 1 must be between 0 and 12.05 seconds"):
        ltx_video_shot_edit.pair_keyframes([IMAGE_0], [bad])


@pytest.mark.parametrize("seconds", [0.0, 5.0, 12.0, 12.05, "12.05"])
def test_pairing_accepts_times_up_to_the_proxys_limit(seconds: Any) -> None:
    assert ltx_video_shot_edit.pair_keyframes([IMAGE_0], [seconds]) == [(IMAGE_0, float(seconds))]


def test_the_time_limit_is_the_frame_cap_at_the_lowest_frame_rate() -> None:
    assert ltx_video_shot_edit.MAX_KEYFRAME_TIME_SECONDS == 241 / 20


def test_a_huge_time_does_not_overflow_the_frame_lookup() -> None:
    assert ltx_video_shot_edit._nearest_frame(1e308, 24.0, 241) == 240
    assert ltx_video_shot_edit._nearest_frame(1e308, 24.0, 0) == round(12.05 * 24)


@pytest.mark.asyncio
async def test_a_time_over_the_limit_is_rejected_before_anything_is_uploaded(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload = mock.AsyncMock(return_value=PUBLIC_VIDEO)
    monkeypatch.setattr(node, "_upload_video_to_public_url", upload)
    node.set_parameter_value("keyframe_times", [13.0])

    with pytest.raises(core_types.NodeError, match="between 0 and 12.05 seconds"):
        await node._build_payload()

    upload.assert_not_called()


def test_the_tooltip_says_a_time_past_the_end_counts_as_the_last_frame(
    node: ltx_video_shot_edit.LTXVideoShotEdit,
) -> None:
    times = node.get_parameter_by_name("keyframe_times")

    assert times is not None
    assert "12.05" in times.tooltip
    assert "last frame" in times.tooltip


def test_pairing_rejects_a_non_numeric_time() -> None:
    with pytest.raises(core_types.NodeError, match="keyframe 1 must be a number of seconds"):
        ltx_video_shot_edit.pair_keyframes([IMAGE_0], ["soon"])


def test_pairing_accepts_numeric_strings_and_ints() -> None:
    assert ltx_video_shot_edit.pair_keyframes([IMAGE_0, IMAGE_1], ["1.5", 2]) == [(IMAGE_0, 1.5), (IMAGE_1, 2.0)]


# --- keyframe rows ---------------------------------------------------------------------------


def _add_rows(node: ltx_video_shot_edit.LTXVideoShotEdit, images: list[Any], times: list[Any]) -> None:
    """Build the keyframe lists row by row, as the editor does, leaving `None` rows unset."""
    for list_name, values in ((KEYFRAME_IMAGES, images), (KEYFRAME_TIMES, times)):
        container = node.get_parameter_by_name(list_name)
        assert isinstance(container, core_types.ParameterList)
        container.clear_list()
        for value in values:
            row = container.add_child_parameter()
            if value is not None:
                node.set_parameter_value(row.name, value)


@pytest.mark.asyncio
async def test_rows_built_one_by_one_are_paired(node: ltx_video_shot_edit.LTXVideoShotEdit) -> None:
    _add_rows(node, [IMAGE_0, IMAGE_1], [0.0, 2.0])

    payload = await node._build_payload()

    assert payload["keyframes"] == [{"image_uri": IMAGE_0, "time": 0.0}, {"image_uri": IMAGE_1, "time": 2.0}]


@pytest.mark.asyncio
async def test_an_empty_image_row_is_reported_instead_of_shifting_the_pairing(
    node: ltx_video_shot_edit.LTXVideoShotEdit,
) -> None:
    # Reading the whole list would drop the empty first row and pair IMAGE_1 with time 0.0.
    _add_rows(node, [None, IMAGE_1], [0.0, 2.0])

    with pytest.raises(core_types.NodeError, match="Keyframe 1 has no image"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_an_empty_time_row_is_reported_instead_of_shifting_the_pairing(
    node: ltx_video_shot_edit.LTXVideoShotEdit,
) -> None:
    _add_rows(node, [IMAGE_0, IMAGE_1], [None, 2.0])

    with pytest.raises(core_types.NodeError, match="Keyframe 1 has no time"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_a_single_empty_time_row_is_a_keyframe_at_zero(node: ltx_video_shot_edit.LTXVideoShotEdit) -> None:
    _add_rows(node, [IMAGE_0], [None])

    assert (await node._build_payload())["keyframes"] == [{"image_uri": IMAGE_0, "time": 0.0}]


def test_pairing_defaults_a_lone_image_with_one_blank_time_row_to_time_zero() -> None:
    assert ltx_video_shot_edit.pair_keyframes([IMAGE_0], [None]) == [(IMAGE_0, 0.0)]
    assert ltx_video_shot_edit.pair_keyframes([IMAGE_0], [[]]) == [(IMAGE_0, 0.0)]
    assert ltx_video_shot_edit.pair_keyframes([IMAGE_0], [""]) == [(IMAGE_0, 0.0)]


def test_a_blank_time_row_is_still_an_error_when_there_are_several_images() -> None:
    with pytest.raises(core_types.NodeError, match="Keyframe 1 has no time"):
        ltx_video_shot_edit.pair_keyframes([IMAGE_0, IMAGE_1], [None, 2.0])
    with pytest.raises(core_types.NodeError, match="Keyframe 1 has no time"):
        ltx_video_shot_edit.pair_keyframes([IMAGE_0, IMAGE_1], [[], []])


# --- keyframe times against the clip ----------------------------------------------------------


@pytest.mark.asyncio
async def test_rejects_two_keyframes_at_the_same_time(node: ltx_video_shot_edit.LTXVideoShotEdit) -> None:
    node.set_parameter_value(
        "keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0), artifacts.ImageUrlArtifact(IMAGE_1)]
    )
    node.set_parameter_value("keyframe_times", [1.0, 1.0])

    with pytest.raises(core_types.NodeError, match="same time"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_rejects_two_keyframes_that_round_to_the_same_frame(node: ltx_video_shot_edit.LTXVideoShotEdit) -> None:
    node.set_parameter_value(
        "keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0), artifacts.ImageUrlArtifact(IMAGE_1)]
    )
    # At 24 fps these are frames 24 and 24 (1.00 and 1.01 s).
    node.set_parameter_value("keyframe_times", [1.0, 1.01])

    with pytest.raises(core_types.NodeError, match="same frame"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_keyframes_either_side_of_a_half_frame_do_not_collide(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    # At 30 fps, 0.15 s is frame 4.5 and rounds up to 5; 0.133 s is frame 3.99 and maps to 4. Python's
    # round() would send 4.5 to 4 as well and wrongly report a collision.
    monkeypatch.setattr(node, "_probe_video", lambda _url: _probe(frames=90, duration=3.0, fps=30.0))
    node.set_parameter_value(
        "keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0), artifacts.ImageUrlArtifact(IMAGE_1)]
    )
    node.set_parameter_value("keyframe_times", [0.15, 0.133])

    payload = await node._build_payload()

    assert [frame["time"] for frame in payload["keyframes"]] == [0.15, 0.133]


@pytest.mark.asyncio
async def test_keyframes_past_the_last_frame_collide_on_the_last_frame(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 241 frames at 24 fps run to 10.04 s. Both times map to the last frame (index 240).
    monkeypatch.setattr(node, "_probe_video", lambda _url: _probe(frames=241, duration=241 / 24, fps=24.0))
    node.set_parameter_value(
        "keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0), artifacts.ImageUrlArtifact(IMAGE_1)]
    )
    node.set_parameter_value("keyframe_times", [10.0, 10.04])

    with pytest.raises(core_types.NodeError, match="same frame"):
        await node._build_payload()


@pytest.mark.parametrize(
    ("seconds", "frame_rate", "frames", "expected"),
    [
        (0.0, 24.0, 100, 0),
        (0.15, 30.0, 90, 5),
        (0.133, 30.0, 90, 4),
        (10.04, 24.0, 241, 240),
        (3.0, 24.0, 0, 72),
    ],
)
def test_nearest_frame(seconds: float, frame_rate: float, frames: int, expected: int) -> None:
    assert ltx_video_shot_edit._nearest_frame(seconds, frame_rate, frames) == expected


@pytest.mark.asyncio
async def test_a_keyframe_past_the_end_of_the_clip_is_sent_for_the_api_to_clamp(
    node: ltx_video_shot_edit.LTXVideoShotEdit,
) -> None:
    # The fixture's clip is 5 s: the API maps a later time to the last frame.
    node.set_parameter_value("keyframe_times", [6.0])

    assert (await node._build_payload())["keyframes"] == [{"image_uri": IMAGE_0, "time": 6.0}]


@pytest.mark.asyncio
async def test_a_keyframe_at_the_last_frame_and_one_past_it_collide(node: ltx_video_shot_edit.LTXVideoShotEdit) -> None:
    # 120 frames at 24 fps: the last frame is at 4.958 s, so 4.96 s and 6 s both land on it.
    node.set_parameter_value(
        "keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0), artifacts.ImageUrlArtifact(IMAGE_1)]
    )
    node.set_parameter_value("keyframe_times", [4.96, 6.0])

    with pytest.raises(core_types.NodeError, match="same frame"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_accepts_a_keyframe_at_the_end_of_the_clip(node: ltx_video_shot_edit.LTXVideoShotEdit) -> None:
    node.set_parameter_value("keyframe_times", [5.0])

    assert (await node._build_payload())["keyframes"][0]["time"] == 5.0


@pytest.mark.asyncio
async def test_time_checks_against_the_clip_are_skipped_when_the_probe_fails(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: None)
    node.set_parameter_value("keyframe_times", [12.05])

    assert (await node._build_payload())["keyframes"][0]["time"] == 12.05


# --- uncertain frame timing and estimated counts ----------------------------------------------


def _two_keyframes(node: ltx_video_shot_edit.LTXVideoShotEdit, first: float, second: float) -> None:
    node.set_parameter_value(
        "keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0), artifacts.ImageUrlArtifact(IMAGE_1)]
    )
    node.set_parameter_value("keyframe_times", [first, second])


@pytest.mark.asyncio
async def test_a_collision_on_a_clip_with_a_dropped_frame_is_a_warning(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A 24 fps clip that lost a frame reads 23.9 on average. Here 1.98 s and 2.01 s both map to frame 48, but
    # the proxy's rate of about 23.9 maps them to frames 47 and 48.
    probed = _parsed({"nb_frames": "120", "duration": "5.02", "avg_frame_rate": "239/10", "r_frame_rate": "24/1"})
    assert probed.frame_timing_uncertain
    monkeypatch.setattr(node, "_probe_video", lambda _url: probed)
    node.status_component = mock.MagicMock()
    _two_keyframes(node, 1.98, 2.01)

    payload = await node._build_payload()

    assert [frame["time"] for frame in payload["keyframes"]] == [1.98, 2.01]
    message = node.status_component.clear_execution_status.call_args.kwargs["initial_message"]
    assert "may fall on the same frame" in message


@pytest.mark.asyncio
async def test_a_collision_on_a_variable_frame_rate_clip_is_a_warning(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed = _parsed({"nb_frames": "75", "duration": "4.8", "avg_frame_rate": "450/29", "r_frame_rate": "30/1"})
    assert probed.variable_frame_rate
    monkeypatch.setattr(node, "_probe_video", lambda _url: probed)
    node.status_component = mock.MagicMock()
    _two_keyframes(node, 1.0, 1.01)

    await node._build_payload()

    assert "may fall on the same frame" in "\n".join(node._run_warnings)


@pytest.mark.asyncio
async def test_an_exact_duplicate_time_is_rejected_even_when_the_timing_is_uncertain(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed = _parsed({"nb_frames": "120", "duration": "5.02", "avg_frame_rate": "239/10", "r_frame_rate": "24/1"})
    monkeypatch.setattr(node, "_probe_video", lambda _url: probed)
    _two_keyframes(node, 2.0, 2.0)

    with pytest.raises(core_types.NodeError, match="same time"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_a_collision_is_still_rejected_when_the_timing_is_certain(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed = _parsed({"nb_frames": "120", "duration": "5.0", "avg_frame_rate": "24/1", "r_frame_rate": "24/1"})
    monkeypatch.setattr(node, "_probe_video", lambda _url: probed)
    _two_keyframes(node, 1.98, 2.01)

    with pytest.raises(core_types.NodeError, match="same frame"):
        await node._build_payload()


def test_times_past_the_end_are_clamped_to_an_estimated_last_frame_and_warned_about(
    node: ltx_video_shot_edit.LTXVideoShotEdit,
) -> None:
    # With 241 frames only estimated, 10.0 s and 10.04 s may share the last frame, so it is a warning.
    probed = ltx_video_vfx_base.VideoProbe(1920, 1080, 241, 10.04, 24.0, frames_exact=False)
    node.status_component = mock.MagicMock()

    node._check_keyframe_times([10.0, 10.04], probed)

    assert "may fall on the same frame" in "\n".join(node._run_warnings)


def test_two_times_past_an_estimated_end_warn_instead_of_mapping_to_different_frames(
    node: ltx_video_shot_edit.LTXVideoShotEdit,
) -> None:
    # A constant 24 fps, 5 s MKV with no frame count is an estimated 120 frames. Unclamped, 8 s and 10 s would
    # be frames 192 and 240. LTX maps both to the last frame and rejects the run.
    probed = ltx_video_vfx_base.VideoProbe(1280, 720, 120, 5.0, 24.0, frames_exact=False, duration_exact=False)
    node.status_component = mock.MagicMock()

    node._check_keyframe_times([8.0, 10.0], probed)

    assert "may fall on the same frame" in "\n".join(node._run_warnings)
    assert "length is only estimated" in "\n".join(node._run_warnings)


def test_one_time_past_an_estimated_end_warns_that_it_counts_as_the_last_frame(
    node: ltx_video_shot_edit.LTXVideoShotEdit,
) -> None:
    probed = ltx_video_vfx_base.VideoProbe(1280, 720, 120, 5.0, 24.0, frames_exact=False, duration_exact=False)
    node.status_component = mock.MagicMock()

    node._check_keyframe_times([1.0, 8.0], probed)

    assert "past the end of the clip" in "\n".join(node._run_warnings)
    assert "last frame" in "\n".join(node._run_warnings)


def test_times_inside_an_estimated_clip_get_no_warning(node: ltx_video_shot_edit.LTXVideoShotEdit) -> None:
    probed = ltx_video_vfx_base.VideoProbe(1280, 720, 120, 5.0, 24.0, frames_exact=False, duration_exact=False)
    node.status_component = mock.MagicMock()

    node._check_keyframe_times([1.0, 4.9], probed)

    assert node._run_warnings == []


def test_times_past_an_exact_end_are_not_warned_about_when_they_do_not_collide(
    node: ltx_video_shot_edit.LTXVideoShotEdit,
) -> None:
    probed = ltx_video_vfx_base.VideoProbe(1280, 720, 120, 5.0, 24.0)
    node.status_component = mock.MagicMock()

    node._check_keyframe_times([1.0, 8.0], probed)

    assert node._run_warnings == []


def test_two_times_past_an_exact_end_are_rejected(node: ltx_video_shot_edit.LTXVideoShotEdit) -> None:
    probed = ltx_video_vfx_base.VideoProbe(1280, 720, 120, 5.0, 24.0)

    with pytest.raises(core_types.NodeError, match="same frame"):
        node._check_keyframe_times([8.0, 10.0], probed)


def test_a_collision_with_uncertain_timing_still_warns_when_the_count_is_exact(
    node: ltx_video_shot_edit.LTXVideoShotEdit,
) -> None:
    probed = ltx_video_vfx_base.VideoProbe(1280, 720, 120, 5.0, 24.0, frame_timing_uncertain=True)
    node.status_component = mock.MagicMock()

    node._check_keyframe_times([8.0, 10.0], probed)

    assert "frame timing is not constant" in "\n".join(node._run_warnings)


@pytest.mark.asyncio
async def test_an_mkv_with_an_estimated_length_and_two_times_past_the_end_is_sent_with_a_warning(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed = _parsed({"avg_frame_rate": "24/1", "r_frame_rate": "24/1", "tags": {"DURATION": "00:00:05.000000000"}})
    assert (probed.frames, probed.frames_exact) == (120, False)
    monkeypatch.setattr(node, "_probe_video", lambda _url: probed)
    node.status_component = mock.MagicMock()
    _two_keyframes(node, 8.0, 10.0)

    payload = await node._build_payload()

    assert [frame["time"] for frame in payload["keyframes"]] == [8.0, 10.0]
    assert "may fall on the same frame" in "\n".join(node._run_warnings)


@pytest.mark.asyncio
async def test_a_trimmed_clip_that_may_have_242_frames_is_sent_with_a_warning(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed = _parsed({"nb_frames": "410", "duration": "10.07", "avg_frame_rate": "24/1", "r_frame_rate": "24/1"})
    monkeypatch.setattr(node, "_probe_video", lambda _url: probed)
    node.status_component = mock.MagicMock()

    assert (await node._build_payload())["video_uri"] == PUBLIC_VIDEO

    assert "about 242 frames" in "\n".join(node._run_warnings)


@pytest.mark.asyncio
async def test_a_clip_with_242_counted_frames_is_rejected(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed = _parsed({"nb_frames": "242", "duration": "10.083333", "avg_frame_rate": "24/1", "r_frame_rate": "24/1"})
    monkeypatch.setattr(node, "_probe_video", lambda _url: probed)

    with pytest.raises(core_types.NodeError, match="has 242 frames"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_a_60_fps_clip_with_a_1_100_time_base_is_still_too_fast_for_shot_edit(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed = _parsed({"nb_frames": "120", "duration": "2.0", "avg_frame_rate": "60/1", "r_frame_rate": "100/1"})
    monkeypatch.setattr(node, "_probe_video", lambda _url: probed)

    with pytest.raises(core_types.NodeError, match="shot edit accepts 20-30 fps"):
        await node._build_payload()


# --- input limits -----------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("fps", [19.0, 31.0])
async def test_rejects_frame_rate_outside_20_to_30(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch, fps: float
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: _probe(fps=fps))

    with pytest.raises(core_types.NodeError, match="20-30 fps"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_accepts_ntsc_frame_rates(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: _probe(fps=30000 / 1001))

    assert (await node._build_payload())["video_uri"] == PUBLIC_VIDEO


@pytest.mark.asyncio
async def test_rejects_more_than_241_frames(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: _probe(frames=242, duration=10.0))

    with pytest.raises(core_types.NodeError, match="up to 241"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_accepts_241_frames(node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: _probe(frames=241, duration=10.0))

    assert (await node._build_payload())["video_uri"] == PUBLIC_VIDEO


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(1921, 1080), (1920, 1081), (1081, 1920 + 1), (2560, 1440)])
async def test_rejects_frames_over_1920_by_1080(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int]
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: _probe(*size))

    with pytest.raises(core_types.NodeError, match="up to 1920x1080"):
        await node._build_payload()


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(1920, 1080), (1080, 1920), (1280, 720)])
async def test_accepts_frames_up_to_1920_by_1080_in_either_orientation(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int]
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: _probe(*size))

    assert (await node._build_payload())["video_uri"] == PUBLIC_VIDEO


@pytest.mark.asyncio
async def test_skips_video_validation_when_probe_fails(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(node, "_probe_video", lambda _url: None)

    assert (await node._build_payload())["video_uri"] == PUBLIC_VIDEO


@pytest.mark.asyncio
async def test_a_bad_second_still_means_no_still_is_uploaded(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload = mock.AsyncMock(return_value="https://storage.example.com/bucket/still.png?sig=1")
    monkeypatch.setattr(node, "_upload_image_to_public_url", upload)
    video_upload = mock.AsyncMock(return_value=PUBLIC_VIDEO)
    monkeypatch.setattr(node, "_upload_video_to_public_url", video_upload)
    node.set_parameter_value("keyframe_images", ["{outputs}/a.png", "{outputs}/b.png"])
    node.set_parameter_value("keyframe_times", [0.0, 2.0])
    reads = iter([_real_png_uri(1920, 1080), _real_png_uri(1080, 1080)])
    monkeypatch.setattr(
        ltx_video_vfx_base.media, "prepare_media_data_uri", mock.AsyncMock(side_effect=lambda *_a, **_k: next(reads))
    )

    with pytest.raises(core_types.NodeError, match="keyframe image 2' is 1080x1080"):
        await node._build_payload()

    upload.assert_not_called()
    video_upload.assert_not_called()


@pytest.mark.asyncio
async def test_a_wrong_format_second_still_means_no_still_is_uploaded(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload = mock.AsyncMock(return_value="https://storage.example.com/bucket/still.png?sig=1")
    monkeypatch.setattr(node, "_upload_image_to_public_url", upload)
    node.set_parameter_value("keyframe_images", ["{outputs}/a.png", "{outputs}/b.gif"])
    node.set_parameter_value("keyframe_times", [0.0, 2.0])
    gif = "data:image/gif;base64," + base64.b64encode(b"GIF89a" + b"\x00" * 48).decode()
    reads = iter([_real_png_uri(1920, 1080), gif])
    monkeypatch.setattr(
        ltx_video_vfx_base.media, "prepare_media_data_uri", mock.AsyncMock(side_effect=lambda *_a, **_k: next(reads))
    )

    with pytest.raises(core_types.NodeError, match="isn't a PNG, JPEG or WEBP"):
        await node._build_payload()

    upload.assert_not_called()


@pytest.mark.asyncio
async def test_every_valid_still_is_uploaded_once_all_have_passed(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    urls = iter([IMAGE_0, IMAGE_1])
    upload = mock.AsyncMock(side_effect=lambda *_a, **_k: next(urls))
    monkeypatch.setattr(node, "_upload_image_to_public_url", upload)
    node.set_parameter_value("keyframe_images", ["{outputs}/a.png", "{outputs}/b.png"])
    node.set_parameter_value("keyframe_times", [0.0, 2.0])
    monkeypatch.setattr(
        ltx_video_vfx_base.media, "prepare_media_data_uri", mock.AsyncMock(return_value=_real_png_uri(1920, 1080))
    )

    payload = await node._build_payload()

    assert [frame["image_uri"] for frame in payload["keyframes"]] == [IMAGE_0, IMAGE_1]
    assert upload.await_count == 2


# --- video format, frame rate and size --------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("codec", ["prores", "vp9", "av1"])
async def test_rejects_codecs_other_than_h264_and_h265(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch, codec: str
) -> None:
    monkeypatch.setattr(
        node, "_probe_video", lambda _url: ltx_video_vfx_base.VideoProbe(1920, 1080, 120, 5.0, 24.0, codec_name=codec)
    )

    with pytest.raises(core_types.NodeError, match="Convert it to H.264 MP4"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_a_variable_frame_rate_video_is_sent_with_a_warning(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        node,
        "_probe_video",
        lambda _url: ltx_video_vfx_base.VideoProbe(1920, 1080, 120, 5.0, 24.0, variable_frame_rate=True),
    )
    node.status_component = mock.MagicMock()

    assert (await node._build_payload())["video_uri"] == PUBLIC_VIDEO

    message = node.status_component.clear_execution_status.call_args.kwargs["initial_message"]
    assert "variable frame rate" in message


@pytest.mark.asyncio
async def test_video_file_size_limit_is_200_mb(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    limit = 200 * 1024 * 1024
    monkeypatch.setattr(
        node, "_probe_video", lambda _url: ltx_video_vfx_base.VideoProbe(1920, 1080, 120, 5.0, 24.0, size_bytes=limit)
    )
    assert (await node._build_payload())["video_uri"] == PUBLIC_VIDEO

    monkeypatch.setattr(
        node,
        "_probe_video",
        lambda _url: ltx_video_vfx_base.VideoProbe(1920, 1080, 120, 5.0, 24.0, size_bytes=limit + 1),
    )
    with pytest.raises(core_types.NodeError, match="over the 200 MB limit"):
        await node._build_payload()


# --- interlaced, soft-telecined and anamorphic sources -----------------------------------------


def _parsed(stream: dict[str, Any]) -> ltx_video_vfx_base.VideoProbe:
    """A probe built from ffprobe stream JSON, through the library's metadata reader."""
    full_stream = {
        "codec_type": "video",
        "codec_name": "h264",
        "r_frame_rate": "0/0",
        "avg_frame_rate": "0/0",
        "time_base": "1/1000",
        "width": 1920,
        "height": 1080,
        **stream,
    }
    metadata = ffmpeg_utils.parse_video_metadata({"streams": [full_stream], "format": {"nb_streams": "1"}})
    probed = ltx_video_vfx_base.video_probe_from_metadata(metadata)
    assert probed is not None
    return probed


@pytest.mark.asyncio
async def test_interlaced_29_97_video_is_not_read_as_59_94_fps(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed = _parsed(
        {"nb_frames": "150", "duration": "5.005", "avg_frame_rate": "30000/1001", "r_frame_rate": "60000/1001"}
    )
    monkeypatch.setattr(node, "_probe_video", lambda _url: probed)

    assert (await node._build_payload())["video_uri"] == PUBLIC_VIDEO


@pytest.mark.asyncio
async def test_soft_telecined_keyframes_are_placed_on_the_film_frames(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed = _parsed(
        {"nb_frames": "120", "duration": "5.005", "avg_frame_rate": "24000/1001", "r_frame_rate": "30000/1001"}
    )
    monkeypatch.setattr(node, "_probe_video", lambda _url: probed)
    node.set_parameter_value(
        "keyframe_images", [artifacts.ImageUrlArtifact(IMAGE_0), artifacts.ImageUrlArtifact(IMAGE_1)]
    )
    # At 23.976 fps, 0.50 s and 0.52 s are both frame 12. At the 29.97 pulldown rate they would be 15 and 16.
    node.set_parameter_value("keyframe_times", [0.5, 0.52])

    with pytest.raises(core_types.NodeError, match="same frame.*23.98 fps"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_anamorphic_source_accepts_a_still_with_its_displayed_aspect_ratio(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Coded 1440x1080 with a 4:3 pixel is shown 1920x1080, so a 1920x1080 still is the right shape.
    probed = _parsed({"width": 1440, "sample_aspect_ratio": "4:3", "nb_frames": "48", "avg_frame_rate": "24/1"})
    monkeypatch.setattr(node, "_probe_video", lambda _url: probed)
    node.set_parameter_value("keyframe_images", ["{outputs}/edit.png"])
    uri = _real_png_uri(1920, 1080)
    monkeypatch.setattr(node, "_upload_image_to_public_url", mock.AsyncMock(return_value=None))
    monkeypatch.setattr(ltx_video_vfx_base.media, "prepare_media_data_uri", mock.AsyncMock(return_value=uri))

    assert (await node._build_payload())["keyframes"][0]["image_uri"] == uri


@pytest.mark.asyncio
async def test_anamorphic_source_rejects_a_still_with_its_coded_aspect_ratio(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed = _parsed({"width": 1440, "sample_aspect_ratio": "4:3", "nb_frames": "48", "avg_frame_rate": "24/1"})
    monkeypatch.setattr(node, "_probe_video", lambda _url: probed)
    node.set_parameter_value("keyframe_images", ["{outputs}/edit.png"])
    monkeypatch.setattr(node, "_upload_image_to_public_url", mock.AsyncMock(return_value=None))
    monkeypatch.setattr(
        ltx_video_vfx_base.media, "prepare_media_data_uri", mock.AsyncMock(return_value=_real_png_uri(1440, 1080))
    )

    with pytest.raises(core_types.NodeError, match="source video is 1920x1080"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_the_size_limit_stays_on_the_coded_size_of_an_anamorphic_source(
    node: ltx_video_shot_edit.LTXVideoShotEdit, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Coded 1920x1080 with a 4:3 pixel shows as 2560x1080, but the limit is judged on the coded frame.
    probed = _parsed({"sample_aspect_ratio": "4:3", "nb_frames": "48", "avg_frame_rate": "24/1"})
    assert probed.displayed_size == (2560, 1080)
    monkeypatch.setattr(node, "_probe_video", lambda _url: probed)

    assert (await node._build_payload())["video_uri"] == PUBLIC_VIDEO


# --- parameters -------------------------------------------------------------------------------


def test_keyframe_lists_are_lists_of_images_and_floats(node: ltx_video_shot_edit.LTXVideoShotEdit) -> None:
    images = node.get_parameter_by_name("keyframe_images")
    times = node.get_parameter_by_name("keyframe_times")

    assert images is not None
    assert times is not None
    assert "list[ImageUrlArtifact]" in images.input_types
    assert times.type == "list[float]"


def test_a_collision_inside_an_estimated_clip_still_raises() -> None:
    """Times that share a frame before clamping collide whatever the length, so an estimated count still raises."""
    node = ltx_video_shot_edit.LTXVideoShotEdit(name="shot_edit_inside_estimated")
    probed = ltx_video_vfx_base.VideoProbe(
        width=1920, height=1080, frames=120, duration_seconds=5.0, frame_rate=24.0, frames_exact=False
    )
    with pytest.raises(core_types.NodeError, match="same frame"):
        node._check_keyframe_times([1.98, 2.01], probed)
