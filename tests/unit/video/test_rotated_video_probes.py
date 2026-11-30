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


def _encode_clip(path: Path, *, rotation: int | None) -> Path:
    """Write a one-second 320x180 clip, optionally carrying a display-matrix rotation."""
    ffmpeg_path, _ = run.get_or_fetch_platform_executables_else_raise()
    source = [ffmpeg_path, "-y", "-f", "lavfi", "-i", "testsrc=size=320x180:duration=1:rate=10"]
    subprocess.run([*source, "-pix_fmt", "yuv420p", str(path)], capture_output=True, check=True)  # noqa: S603
    if rotation is None:
        return path

    # `-display_rotation` is an input option, so the rotation is applied by remuxing.
    rotated = path.with_name(f"rotated_{path.name}")
    remux = [ffmpeg_path, "-y", "-display_rotation", str(rotation), "-i", str(path), "-c", "copy", str(rotated)]
    subprocess.run(remux, capture_output=True, check=True)  # noqa: S603
    return rotated


@pytest.mark.parametrize(("rotation", "expected_size"), [(None, (320, 180)), (90, (180, 320)), (180, (320, 180))])
def test_concatenate_videos_sizes_clips_by_their_displayed_frame(
    tmp_path: Path, rotation: int | None, expected_size: tuple[int, int]
) -> None:
    clip = _encode_clip(tmp_path / "clip.mp4", rotation=rotation)
    node = ConcatenateVideos(name="test_concatenate_videos")

    assert node._get_video_dimensions(str(clip)) == expected_size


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
