"""Video probes report the frame ffmpeg decodes, not the stored one.

Phone footage is stored landscape with a 90 degree display rotation, and ffmpeg auto-rotates
it on decode, so anything sizing filters or frames from a probe must swap the stored size.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest
from static_ffmpeg import run  # type: ignore[import-untyped]

from griptape_nodes_library.utils.ffmpeg_utils import extract_video_metadata_structured
from griptape_nodes_library.video.combine_masks_video import CombineMasksVideo
from griptape_nodes_library.video.concatenate_videos import ConcatenateVideos

if TYPE_CHECKING:
    from pathlib import Path


def _encode_clip(path: Path, *, rotation: int | None, size: str = "320x180") -> Path:
    """Write a one-second clip, optionally carrying a display-matrix rotation."""
    ffmpeg_path, _ = run.get_or_fetch_platform_executables_else_raise()
    source = [ffmpeg_path, "-y", "-f", "lavfi", "-i", f"testsrc=size={size}:duration=1:rate=10"]
    subprocess.run([*source, "-pix_fmt", "yuv420p", str(path)], capture_output=True, check=True)  # noqa: S603
    if rotation is None:
        return path

    # `-display_rotation` is an input option, so the rotation is applied by remuxing.
    rotated = path.with_name(f"rotated_{path.name}")
    remux = [ffmpeg_path, "-y", "-display_rotation", str(rotation), "-i", str(path), "-c", "copy", str(rotated)]
    subprocess.run(remux, capture_output=True, check=True)  # noqa: S603
    return rotated


@pytest.mark.parametrize(
    ("rotation", "expected_frame"), [(None, (320, 180, 0)), (90, (180, 320, 90)), (180, (320, 180, 180))]
)
def test_concatenate_videos_probes_the_displayed_frame_and_rotation(
    tmp_path: Path, rotation: int | None, expected_frame: tuple[int, int, int]
) -> None:
    clip = _encode_clip(tmp_path / "clip.mp4", rotation=rotation)
    node = ConcatenateVideos(name="test_concatenate_videos")

    assert node._get_video_frame(str(clip)) == expected_frame


@pytest.mark.parametrize("phone_first", [False, True])
def test_concatenate_videos_re_encodes_a_rotated_clip_joined_with_an_upright_one(
    tmp_path: Path, *, phone_first: bool
) -> None:
    """The concat demuxer applies the first clip's rotation to all, so mixed clips must carry none."""
    portrait = _encode_clip(tmp_path / "portrait.mp4", rotation=None, size="180x320")
    phone = _encode_clip(tmp_path / "phone.mp4", rotation=90)
    clips = [phone, portrait] if phone_first else [portrait, phone]
    node = ConcatenateVideos(name="test_concatenate_videos")

    processed = node._process_video_dimensions(clips, tmp_path, [])

    assert processed[clips.index(portrait)] == portrait
    re_encoded = processed[clips.index(phone)]
    assert re_encoded != phone
    assert node._get_video_frame(str(re_encoded)) == (180, 320, 0)


def test_concatenate_videos_keeps_clips_that_share_a_rotation(tmp_path: Path) -> None:
    clips = [_encode_clip(tmp_path / f"phone_{i}.mp4", rotation=90) for i in range(2)]
    node = ConcatenateVideos(name="test_concatenate_videos")

    assert node._process_video_dimensions(clips, tmp_path, []) == clips


@pytest.mark.parametrize(("rotation", "expected_size"), [(None, (320, 180)), (90, (180, 320))])
def test_combine_masks_video_sizes_masks_by_their_displayed_frame(
    tmp_path: Path, rotation: int | None, expected_size: tuple[int, int]
) -> None:
    clip = _encode_clip(tmp_path / "mask.mp4", rotation=rotation)
    node = CombineMasksVideo(name="test_combine_masks_video")
    _, ffprobe_path = run.get_or_fetch_platform_executables_else_raise()

    props = node._get_video_properties(str(clip), ffprobe_path)

    assert (props["width"], props["height"]) == expected_size


@pytest.mark.parametrize(
    ("rotation", "expected_size", "expected_aspect"), [(None, (320, 180), "16:9"), (90, (180, 320), "9:16")]
)
def test_video_metadata_reports_the_displayed_frame(
    tmp_path: Path, rotation: int | None, expected_size: tuple[int, int], expected_aspect: str
) -> None:
    clip = _encode_clip(tmp_path / "clip.mp4", rotation=rotation)

    dimensions = extract_video_metadata_structured(str(clip)).dimensions

    assert (dimensions.width, dimensions.height) == expected_size
    assert dimensions.aspect_ratio_string == expected_aspect
    assert dimensions.aspect_ratio_decimal == pytest.approx(expected_size[0] / expected_size[1])
