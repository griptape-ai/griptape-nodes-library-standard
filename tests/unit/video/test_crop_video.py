"""Tests for CropVideo's crop editor widget and the settings it syncs."""

from __future__ import annotations

import json
import subprocess

import pytest

from griptape_nodes_library.video.crop_video import CROP_PARAMETERS, CropVideo


def test_the_editor_syncs_the_crop_settings() -> None:
    node = CropVideo(name="test_crop_video")

    editor = node.get_parameter_by_name("crop_editor")
    assert editor is not None
    assert editor.ui_options["synced_parameters"] == CROP_PARAMETERS
    for name in CROP_PARAMETERS:
        assert node.get_parameter_by_name(name) is not None, name


def test_the_editor_value_holds_only_the_video() -> None:
    node = CropVideo(name="test_crop_video")

    assert set(node.get_parameter_value("crop_editor")) == {
        "video_url",
        "video_path",
        "video_width",
        "video_height",
        "total_frames",
    }


def test_choosing_custom_shows_the_custom_fields() -> None:
    node = CropVideo(name="test_crop_video")

    node.set_parameter_value("crop_position", "Custom")

    custom_left = node.get_parameter_by_name("custom_left")
    assert custom_left is not None
    assert custom_left.ui_options.get("hide") is not True


@pytest.mark.parametrize(("width", "height"), [(0, 0), (100, 0), (0, 100), (-10, 100)])
def test_a_custom_size_of_zero_fails_validation(width: int, height: int) -> None:
    node = CropVideo(name="test_crop_video")
    node.set_parameter_value("custom_width", width)
    node.set_parameter_value("custom_height", height)

    errors = node._validate_custom_parameters()

    assert errors is not None
    assert f"crop size is {width}x{height}" in str(errors[0])


def test_the_default_settings_fail_validation_before_the_run() -> None:
    node = CropVideo(name="test_crop_video")

    errors = node.validate_before_node_run() or []

    assert any("crop size is 0x0" in str(error) for error in errors)


def test_an_unrecognized_crop_size_fails_validation() -> None:
    node = CropVideo(name="test_crop_video")
    node.parameter_values["crop_size"] = "wide"

    errors = node._validate_custom_parameters()

    assert errors is not None
    assert "'wide'" in str(errors[0])


@pytest.mark.parametrize(
    ("values"),
    [
        {"custom_width": 100, "custom_height": 100},
        {"crop_size": "720p (1280x720)"},
    ],
)
def test_a_crop_size_above_zero_passes_validation(values: dict[str, object]) -> None:
    node = CropVideo(name="test_crop_video")
    for name, value in values.items():
        node.set_parameter_value(name, value)

    assert node._validate_custom_parameters() is None


def test_the_defaults_are_unchanged() -> None:
    node = CropVideo(name="test_crop_video")

    assert node.get_parameter_value("crop_size") == "Custom"
    assert node.get_parameter_value("custom_width") == 0
    assert node.get_parameter_value("custom_height") == 0


def test_a_rotation_tagged_vertical_video_is_cropped_in_its_displayed_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    # Stored as 640x360 with a 90 degree rotation tag; ffmpeg decodes it as 360x640.
    stream = {
        "width": 640,
        "height": 360,
        "r_frame_rate": "30/1",
        "duration": "2.0",
        "side_data_list": [{"side_data_type": "Display Matrix", "rotation": 90}],
    }
    stdout = json.dumps({"streams": [stream]})
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")
    )
    node = CropVideo(name="test_crop_video")
    monkeypatch.setattr(node, "_get_ffmpeg_paths", lambda: ("ffmpeg", "ffprobe"))
    monkeypatch.setattr(node, "_detect_audio_stream", lambda *_args: False)
    node.set_parameter_value("custom_width", 640)
    node.set_parameter_value("custom_height", 360)

    cmd = node._build_ffmpeg_command("/tmp/vertical.mp4", "/tmp/out.mp4", 30.0)

    assert "crop=360:360:0:140" in cmd[cmd.index("-vf") + 1]
