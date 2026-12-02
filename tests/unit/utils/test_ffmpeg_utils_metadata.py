"""Video metadata from ffprobe JSON: the stream and container details the LTX VFX nodes rely on."""

from __future__ import annotations

import json
import subprocess
import types
from typing import Any
from unittest import mock

import pytest

from griptape_nodes_library.utils import ffmpeg_utils

STREAM: dict[str, Any] = {
    "codec_type": "video",
    "codec_name": "h264",
    "width": 1920,
    "height": 1080,
    "r_frame_rate": "24/1",
    "avg_frame_rate": "24/1",
    "time_base": "1/12288",
}


def _scope_subprocess_to_ffmpeg_utils(monkeypatch: pytest.MonkeyPatch, run: mock.MagicMock) -> None:
    """Fake `subprocess.run` for `ffmpeg_utils` only, so no other caller (the engine's GPU probe) sees it."""
    scoped = types.SimpleNamespace(
        run=run, TimeoutExpired=subprocess.TimeoutExpired, CalledProcessError=subprocess.CalledProcessError
    )
    monkeypatch.setattr(ffmpeg_utils, "subprocess", scoped)


def _metadata(stream: dict[str, Any] | None = None, fmt: dict[str, Any] | None = None) -> ffmpeg_utils.VideoMetadata:
    return ffmpeg_utils.parse_video_metadata({"streams": [{**STREAM, **(stream or {})}], "format": fmt or {}})


# --- the stream's own duration ----------------------------------------------------------------


def test_stream_duration_is_read_from_the_stream() -> None:
    details = _metadata({"duration": "8.083333"}, {"duration": "11.0"}).file_details

    assert details.optional_stream_duration == pytest.approx(8.083333)
    assert details.optional_format_duration == 11.0


@pytest.mark.parametrize("key", ["DURATION", "DURATION-eng", "duration", "Duration"])
def test_stream_duration_falls_back_to_a_matroska_duration_tag(key: str) -> None:
    details = _metadata({"tags": {key: "00:00:10.000000000"}}, {"duration": "11.023"}).file_details

    assert details.optional_stream_duration == 10.0
    assert details.optional_format_duration == 11.023


def test_a_duration_tag_with_hours_and_minutes_is_added_up() -> None:
    details = _metadata({"tags": {"DURATION": "01:02:03.500000000"}}).file_details

    assert details.optional_stream_duration == pytest.approx(3723.5)


def test_the_stream_duration_wins_over_its_tag() -> None:
    details = _metadata({"duration": "4.0", "tags": {"DURATION": "00:00:09.000000000"}}).file_details

    assert details.optional_stream_duration == 4.0


@pytest.mark.parametrize("value", ["", "N/A", "10", "aa:bb:cc", "00:00:00.000000000", 12])
def test_an_unreadable_or_zero_duration_tag_is_no_duration(value: Any) -> None:
    details = _metadata({"tags": {"DURATION": value}}).file_details

    assert details.optional_stream_duration is None


def test_a_duration_tag_is_marked_as_a_tag_and_a_stream_duration_is_not() -> None:
    assert _metadata({"duration": "4.0"}).file_details.optional_stream_duration_from_tag is False
    assert _metadata({"tags": {"DURATION": "00:00:10.0"}}).file_details.optional_stream_duration_from_tag is True
    assert _metadata().file_details.optional_stream_duration_from_tag is False


def test_a_duration_tag_has_the_streams_start_time_taken_off() -> None:
    # Some muxers write the stream's end timestamp, so a clip starting at 1 s with a 21 s tag lasts 20 s.
    details = _metadata({"start_time": "1.000000", "tags": {"DURATION": "00:00:21.000000000"}}).file_details

    assert details.optional_stream_duration == pytest.approx(20.0)


@pytest.mark.parametrize("start_time", ["0.000000", "N/A", "-1.0", "21.0", "99", "nan", "inf"])
def test_a_start_time_that_cannot_be_taken_off_leaves_the_tag_as_it_is(start_time: str) -> None:
    details = _metadata({"start_time": start_time, "tags": {"DURATION": "00:00:21.000000000"}}).file_details

    assert details.optional_stream_duration == 21.0


def test_the_streams_own_duration_is_not_reduced_by_its_start_time() -> None:
    details = _metadata({"start_time": "1.0", "duration": "20.0"}).file_details

    assert details.optional_stream_duration == 20.0


def test_the_plain_duration_tag_wins_whatever_the_order_of_the_tags() -> None:
    tags = {
        "DURATION_NOTE": "00:33:00.000000000",
        "DURATION-eng": "00:00:09.000000000",
        "DURATION": "00:00:10.000000000",
    }

    assert _metadata({"tags": tags}).file_details.optional_stream_duration == 10.0


def test_a_language_tagged_duration_is_the_fallback() -> None:
    tags = {"DURATION_NOTE": "00:33:00.000000000", "DURATION-eng": "00:00:09.000000000"}

    assert _metadata({"tags": tags}).file_details.optional_stream_duration == 9.0


@pytest.mark.parametrize("key", ["DURATION_NOTE", "DURATIONS", "duration_ms", "durations", "DURATION NOTE"])
def test_tags_that_only_start_with_duration_are_not_durations(key: str) -> None:
    details = _metadata({"tags": {key: "00:33:00.000000000"}}).file_details

    assert details.optional_stream_duration is None


@pytest.mark.parametrize(
    "value",
    [
        "9" * 400 + ":00:00",
        "00:00:1e999",
        "00:00:inf",
        "00:00:nan",
        "1e999:00:00",
        "00:00:00:00",
        "ten",
        "",
        "-00:00:10",
        "00:-5:00",
    ],
)
def test_malformed_non_finite_or_overflowing_duration_tags_are_ignored(value: str) -> None:
    details = _metadata({"tags": {"DURATION": value}}).file_details

    assert details.optional_stream_duration is None


def test_an_overflowing_duration_tag_does_not_empty_the_player_metadata() -> None:
    stream = {**STREAM, "tags": {"DURATION_NOTE": "9" * 400 + ":00:00", "DURATION": "9" * 400 + ":00:00"}}
    metadata = ffmpeg_utils.parse_video_metadata({"streams": [stream], "format": {"duration": "5.0"}})

    player = ffmpeg_utils.video_metadata_to_player_dict(metadata, "clip.mkv")

    assert player["duration_seconds"] == 5.0


def test_an_overflowing_duration_tag_falls_back_to_a_usable_one() -> None:
    tags = {"DURATION": "9" * 400 + ":00:00", "DURATION-eng": "00:00:09.000000000"}

    assert _metadata({"tags": tags}).file_details.optional_stream_duration == 9.0


def test_a_malformed_duration_tag_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger="griptape_nodes"):
        _metadata({"tags": {"DURATION": "ten"}})

    assert "duration tag" in caplog.text


def test_a_stream_without_a_duration_or_tags_has_no_stream_duration() -> None:
    assert _metadata({"duration": "N/A"}).file_details.optional_stream_duration is None
    assert _metadata({"tags": {"title": "clip"}}).file_details.optional_stream_duration is None
    assert _metadata().file_details.optional_stream_duration is None


def test_the_stream_duration_reader_ignores_tags_that_are_not_a_dict() -> None:
    assert ffmpeg_utils._parse_stream_duration({"tags": "not a dict"}) == (None, False)


def test_the_merged_duration_keeps_its_meaning() -> None:
    # `optional_duration` is the stream's `duration` if known, else the container's: it never reads tags.
    assert _metadata({"duration": "4.0"}, {"duration": "9.0"}).file_details.optional_duration == 4.0
    assert _metadata({}, {"duration": "9.0"}).file_details.optional_duration == 9.0
    assert (
        _metadata({"tags": {"DURATION": "00:00:10.000000000"}}, {"duration": "9.0"}).file_details.optional_duration
        == 9.0
    )
    assert _metadata().file_details.optional_duration is None


def test_the_format_duration_is_none_when_the_container_has_none() -> None:
    assert _metadata({"duration": "4.0"}).file_details.optional_format_duration is None


# --- the container's stream count -------------------------------------------------------------


@pytest.mark.parametrize(("raw", "expected"), [(2, 2), ("1", 1), (None, None), ("N/A", None)])
def test_stream_count_is_read_from_the_container(raw: Any, expected: int | None) -> None:
    fmt = {} if raw is None else {"nb_streams": raw}

    assert _metadata(fmt=fmt).file_details.optional_stream_count == expected


# --- rotation ---------------------------------------------------------------------------------


def test_a_display_matrix_quarter_turn_is_reported() -> None:
    assert _metadata({"side_data_list": [{"rotation": -90}]}).dimensions.optional_quarter_turned is True
    assert _metadata({"side_data_list": [{"rotation": 270}]}).dimensions.optional_quarter_turned is True


def test_no_rotation_or_a_half_turn_is_not_a_quarter_turn() -> None:
    assert _metadata().dimensions.optional_quarter_turned is False
    assert _metadata({"side_data_list": [{"rotation": 180}]}).dimensions.optional_quarter_turned is False


def test_a_quarter_turn_is_reported_with_the_sides_already_swapped() -> None:
    # The metadata reader reports the size a player shows, so the flag only says that the swap happened.
    dimensions = _metadata({"side_data_list": [{"rotation": -90}]}).dimensions

    assert (dimensions.width, dimensions.height) == (1080, 1920)
    assert dimensions.optional_quarter_turned is True


def test_a_rotate_tag_is_a_quarter_turn_too() -> None:
    dimensions = _metadata({"tags": {"rotate": "90"}}).dimensions

    assert (dimensions.width, dimensions.height) == (1080, 1920)
    assert dimensions.optional_quarter_turned is True


# --- public parsers ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fraction", "expected"),
    [("30000/1001", 30000 / 1001), ("25/1", 25.0), ("0/0", 0.0), ("", 0.0), ("25", 0.0), ("a/b", 0.0), ("1/0", 0.0)],
)
def test_parse_fraction_string(fraction: str, expected: float) -> None:
    assert ffmpeg_utils.parse_fraction_string(fraction) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("4:3", 4 / 3),
        ("4/3", 4 / 3),
        ("3:4", 0.75),
        ("1:1", 1.0),
        # ffprobe writes "0:1" when the stream doesn't say; missing and malformed values read the same way.
        ("0:1", 1.0),
        ("N/A", 1.0),
        ("0:0", 1.0),
        ("4:0", 1.0),
        ("-1:1", 1.0),
        ("abc", 1.0),
        ("", 1.0),
        (None, 1.0),
    ],
)
def test_parse_sample_aspect_ratio(value: str | None, expected: float) -> None:
    assert ffmpeg_utils.parse_sample_aspect_ratio(value) == pytest.approx(expected)


# --- the other fields are untouched -----------------------------------------------------------


def test_the_existing_fields_are_unchanged() -> None:
    metadata = _metadata(
        {"nb_frames": "48", "sample_aspect_ratio": "4:3", "display_aspect_ratio": "16:9", "duration": "2.0"},
        {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "size": "1234", "duration": "2.0", "nb_streams": 2},
    )

    assert metadata.file_details.codec_name == "h264"
    assert metadata.file_details.optional_file_size == 1234
    assert metadata.file_details.optional_format_name == "mov,mp4,m4a,3gp,3g2,mj2"
    assert metadata.dimensions.optional_sample_aspect_ratio == "4:3"
    assert metadata.dimensions.aspect_ratio_string == "16:9"
    assert metadata.frame_details.optional_nb_frames == 48
    assert metadata.frame_details.frame_rate == 24.0


def test_a_missing_video_stream_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="no video streams"):
        ffmpeg_utils.parse_video_metadata({"streams": []})


def test_a_stream_without_a_frame_size_is_a_value_error() -> None:
    stream = {key: value for key, value in STREAM.items() if key != "width"}

    with pytest.raises(ValueError, match="required field missing"):
        ffmpeg_utils.parse_video_metadata({"streams": [stream]})


def test_extract_video_metadata_structured_reads_the_new_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    data = {
        "streams": [{**STREAM, "tags": {"DURATION": "00:00:10.000000000"}}],
        "format": {"duration": "11.0", "nb_streams": 2},
    }
    monkeypatch.setattr(ffmpeg_utils, "get_ffprobe_path", lambda: "ffprobe")
    run = mock.MagicMock(return_value=mock.MagicMock(stdout=json.dumps(data)))
    _scope_subprocess_to_ffmpeg_utils(monkeypatch, run)

    details = ffmpeg_utils.extract_video_metadata_structured("clip.mkv").file_details

    assert (details.optional_stream_duration, details.optional_format_duration, details.optional_stream_count) == (
        10.0,
        11.0,
        2,
    )
    assert run.call_args.args[0][-1] == "clip.mkv"
    assert "-show_streams" in run.call_args.args[0]
    assert "-show_format" in run.call_args.args[0]


def test_extract_video_metadata_structured_still_raises_value_error_when_ffprobe_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ffmpeg_utils, "get_ffprobe_path", lambda: "ffprobe")
    _scope_subprocess_to_ffmpeg_utils(
        monkeypatch, mock.MagicMock(side_effect=subprocess.CalledProcessError(1, "ffprobe", stderr="bad"))
    )

    with pytest.raises(ValueError, match="ffprobe failed: bad"):
        ffmpeg_utils.extract_video_metadata_structured("clip.mkv")
