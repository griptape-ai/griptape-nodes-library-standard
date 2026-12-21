"""Tests for ReplaceAudio, run against real FFmpeg output."""

from __future__ import annotations

import array
import json
import re
import subprocess
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from griptape.artifacts.audio_url_artifact import AudioUrlArtifact
from griptape.artifacts.video_url_artifact import VideoUrlArtifact
from static_ffmpeg import run  # type: ignore[import-untyped]

from griptape_nodes_library.video.replace_audio import ReplaceAudio

if TYPE_CHECKING:
    from pathlib import Path

VIDEO_SECONDS = 2.0
FRAME_RATE = 24.0
DURATION_TOLERANCE = 0.15
AUDIBLE = 1000
SILENT = 100


@pytest.fixture(scope="session")
def ffmpeg_paths() -> tuple[str, str]:
    """The FFmpeg and FFprobe the node ships with, so CI tests what users run and nothing skips for want of a PATH."""
    return run.get_or_fetch_platform_executables_else_raise()


@pytest.fixture
def ffmpeg(ffmpeg_paths: tuple[str, str]) -> str:
    return ffmpeg_paths[0]


@pytest.fixture
def ffprobe(ffmpeg_paths: tuple[str, str]) -> str:
    return ffmpeg_paths[1]


@pytest.fixture
def node() -> ReplaceAudio:
    return ReplaceAudio(name="Replace Audio")


def _make(ffmpeg: str, path: Path, *inputs: str, extra: tuple[str, ...] = ()) -> Path:
    cmd = [ffmpeg, "-v", "error", *[arg for source in inputs for arg in ("-f", "lavfi", "-i", source)], *extra]
    subprocess.run([*cmd, "-y", str(path)], check=True)  # noqa: S603
    return path


def _sine(ffmpeg: str, path: Path, seconds: float, *, extra: tuple[str, ...] = ()) -> AudioUrlArtifact:
    _make(ffmpeg, path, f"sine=frequency=440:duration={seconds}", extra=extra)
    return AudioUrlArtifact(str(path))


@pytest.fixture
def video_with_audio(tmp_path: Path, ffmpeg: str) -> Path:
    """A two-second video carrying a 220 Hz tone that the tests expect to be replaced."""
    return _make(
        ffmpeg,
        tmp_path / "target.mp4",
        f"testsrc=size=64x64:rate=24:duration={VIDEO_SECONDS}",
        f"sine=frequency=220:duration={VIDEO_SECONDS}",
        extra=("-c:v", "libx264", "-pix_fmt", "yuv420p"),
    )


def _probe(ffprobe: str, path: Path) -> dict[str, Any]:
    result = subprocess.run(  # noqa: S603
        [ffprobe, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


def _peak(ffmpeg: str, path: Path, start: float, seconds: float) -> int:
    """The loudest sample of a stretch of a file's audio, so a test can tell sound from silence."""
    cmd = [ffmpeg, "-v", "error", "-ss", str(start), "-t", str(seconds), "-i", str(path)]
    raw = subprocess.run(  # noqa: S603
        [*cmd, "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"], capture_output=True, check=True
    ).stdout
    return max(abs(sample) for sample in array.array("h", raw))


def _command(
    node: ReplaceAudio, video: Path, tracks: list[tuple[Any, int]], output: Path, *, stretch_audio: bool = False
) -> list[str]:
    return node._build_ffmpeg_command(
        str(video), str(output), FRAME_RATE, audio_tracks=tracks, stretch_audio=stretch_audio
    )


def _run(
    node: ReplaceAudio, video: Path, tracks: list[tuple[Any, int]], output: Path, *, stretch_audio: bool = False
) -> None:
    cmd = _command(node, video, tracks, output, stretch_audio=stretch_audio)
    subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60)  # noqa: S603


@pytest.mark.parametrize("audio_seconds", [0.5, 5.0], ids=["shorter_audio", "longer_audio"])
@pytest.mark.parametrize("stretch_audio", [False, True], ids=["trim", "stretch"])
def test_the_result_is_as_long_as_the_video(
    node: ReplaceAudio,
    ffmpeg: str,
    ffprobe: str,
    tmp_path: Path,
    video_with_audio: Path,
    audio_seconds: float,
    *,
    stretch_audio: bool,
) -> None:
    audio = _sine(ffmpeg, tmp_path / "new.wav", audio_seconds)
    output = tmp_path / "out.mp4"

    _run(node, video_with_audio, [(audio, 0)], output, stretch_audio=stretch_audio)

    probed = _probe(ffprobe, output)
    assert abs(float(probed["format"]["duration"]) - VIDEO_SECONDS) < DURATION_TOLERANCE
    assert [stream["codec_type"] for stream in probed["streams"]] == ["video", "audio"]


def test_the_picture_is_copied_not_re_encoded(
    node: ReplaceAudio, ffmpeg: str, ffprobe: str, tmp_path: Path, video_with_audio: Path
) -> None:
    audio = _sine(ffmpeg, tmp_path / "new.wav", 1.0)
    output = tmp_path / "out.mp4"

    _run(node, video_with_audio, [(audio, 0)], output)

    before = _probe(ffprobe, video_with_audio)["streams"][0]
    after = _probe(ffprobe, output)["streams"][0]
    assert after["codec_name"] == before["codec_name"]
    assert after["nb_frames"] == before["nb_frames"]


def test_the_old_audio_is_gone(node: ReplaceAudio, ffmpeg: str, tmp_path: Path, video_with_audio: Path) -> None:
    """The target carries a tone the whole way through, so any of it left over would sound in the silent gap."""
    audio = _sine(ffmpeg, tmp_path / "new.wav", 0.5)
    output = tmp_path / "out.mp4"

    _run(node, video_with_audio, [(audio, 0)], output)

    assert _peak(ffmpeg, output, 0.0, 0.4) > AUDIBLE
    assert _peak(ffmpeg, output, 1.0, 0.8) < SILENT


def test_a_video_can_be_the_audio_source(node: ReplaceAudio, ffmpeg: str, ffprobe: str, tmp_path: Path) -> None:
    target = _make(
        ffmpeg,
        tmp_path / "target.mp4",
        f"testsrc=size=64x64:rate=24:duration={VIDEO_SECONDS}",
        extra=("-c:v", "libx264", "-pix_fmt", "yuv420p"),
    )
    source = _make(
        ffmpeg,
        tmp_path / "source.mp4",
        "testsrc=size=32x32:rate=24:duration=3",
        "sine=frequency=440:duration=3",
        extra=("-c:v", "libx264", "-pix_fmt", "yuv420p"),
    )
    output = tmp_path / "out.mp4"

    _run(node, target, [(VideoUrlArtifact(str(source)), 0)], output)

    streams = _probe(ffprobe, output)["streams"]
    assert [stream["codec_type"] for stream in streams] == ["video", "audio"]
    assert streams[0]["width"] == 64


def test_a_serialized_audio_artifact_is_accepted(
    node: ReplaceAudio, ffmpeg: str, tmp_path: Path, video_with_audio: Path
) -> None:
    audio = {"type": "AudioUrlArtifact", "value": _sine(ffmpeg, tmp_path / "new.wav", 1.0).value}
    output = tmp_path / "out.mp4"

    _run(node, video_with_audio, [(audio, 0)], output)

    assert output.stat().st_size > 0


def test_a_start_frame_delays_its_audio(
    node: ReplaceAudio, ffmpeg: str, tmp_path: Path, video_with_audio: Path
) -> None:
    audio = _sine(ffmpeg, tmp_path / "new.wav", 0.5)
    output = tmp_path / "out.mp4"

    _run(node, video_with_audio, [(audio, 36)], output)  # frame 36 at 24 fps is 1.5 s

    assert _peak(ffmpeg, output, 0.0, 1.3) < SILENT
    assert _peak(ffmpeg, output, 1.55, 0.3) > AUDIBLE


@pytest.mark.parametrize("voice_first", [True, False], ids=["voice_first", "music_first"])
def test_the_mix_is_stereo_48k_whatever_order_the_items_come_in(
    node: ReplaceAudio,
    ffmpeg: str,
    ffprobe: str,
    tmp_path: Path,
    video_with_audio: Path,
    *,
    voice_first: bool,
) -> None:
    """The mix takes its format from the first item, so a mono 24 kHz voice-over first used to flatten the music."""
    voice = _sine(ffmpeg, tmp_path / "voice.wav", 1.0, extra=("-ac", "1", "-ar", "24000"))
    music = _sine(ffmpeg, tmp_path / "music.wav", 1.0, extra=("-ac", "2", "-ar", "48000"))
    tracks = [(voice, 0), (music, 0)] if voice_first else [(music, 0), (voice, 0)]
    output = tmp_path / "out.mp4"

    _run(node, video_with_audio, tracks, output)

    audio_stream = _probe(ffprobe, output)["streams"][1]
    assert audio_stream["channels"] == 2
    assert int(audio_stream["sample_rate"]) == 48000


def test_audio_items_are_layered(
    node: ReplaceAudio, ffmpeg: str, ffprobe: str, tmp_path: Path, video_with_audio: Path
) -> None:
    first = _sine(ffmpeg, tmp_path / "first.wav", 0.5)
    second = _sine(ffmpeg, tmp_path / "second.wav", 0.5)
    output = tmp_path / "out.mp4"

    _run(node, video_with_audio, [(first, 0), (second, 36)], output)

    probed = _probe(ffprobe, output)
    assert abs(float(probed["format"]["duration"]) - VIDEO_SECONDS) < DURATION_TOLERANCE
    assert _peak(ffmpeg, output, 0.0, 0.4) > AUDIBLE
    assert _peak(ffmpeg, output, 0.7, 0.6) < SILENT
    assert _peak(ffmpeg, output, 1.55, 0.3) > AUDIBLE


def test_overlapping_audio_items_keep_their_own_level(
    node: ReplaceAudio, ffmpeg: str, tmp_path: Path, video_with_audio: Path
) -> None:
    alone = tmp_path / "alone.mp4"
    both = tmp_path / "both.mp4"
    one = _sine(ffmpeg, tmp_path / "one.wav", 1.0)
    two = _sine(ffmpeg, tmp_path / "two.wav", 1.0)

    _run(node, video_with_audio, [(one, 0)], alone)
    _run(node, video_with_audio, [(one, 0), (two, 0)], both)

    # Two identical tones add up, where an averaging mix would leave the level as it was.
    assert _peak(ffmpeg, both, 0.1, 0.5) > _peak(ffmpeg, alone, 0.1, 0.5) * 1.5


def test_stretching_fits_each_item_from_its_start_to_the_end_of_the_video(
    node: ReplaceAudio, ffmpeg: str, tmp_path: Path, video_with_audio: Path
) -> None:
    audio = _sine(ffmpeg, tmp_path / "new.wav", 5.0)

    # 5 s of audio into the 1 s left after frame 24 is 5x faster: 2.0, 2.0, then 1.25, and a 1000 ms delay.
    cmd = _command(node, video_with_audio, [(audio, 24)], tmp_path / "out.mp4", stretch_audio=True)

    assert "atempo=2.0,atempo=2.0,atempo=1.25,adelay=1000:all=1" in cmd[cmd.index("-filter_complex") + 1]


@pytest.mark.parametrize(
    ("container", "codecs"),
    [
        ("mp4", ("-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac")),
        ("mkv", ("-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac")),
        ("webm", ("-c:v", "libvpx-vp9", "-c:a", "libopus")),
    ],
)
def test_stretching_a_video_source_uses_its_audio_not_its_picture(
    node: ReplaceAudio,
    ffmpeg: str,
    tmp_path: Path,
    video_with_audio: Path,
    container: str,
    codecs: tuple[str, ...],
) -> None:
    """A 3 s video holding 1.5 s of audio, stretched onto 2 s, needs 0.75x. The picture's 3 s would give 1.5x.

    webm and mkv report no duration for the audio stream and keep its length in a tag, so each container is tried.
    """
    source = _make(
        ffmpeg,
        tmp_path / f"source.{container}",
        "testsrc=size=32x32:rate=24:duration=3",
        "sine=frequency=440:duration=1.5",
        extra=codecs,
    )

    cmd = _command(
        node, video_with_audio, [(VideoUrlArtifact(str(source)), 0)], tmp_path / "out.mp4", stretch_audio=True
    )

    match = re.search(r"atempo=([\d.]+)[,\[]", cmd[cmd.index("-filter_complex") + 1])
    assert match is not None
    assert float(match.group(1)) == pytest.approx(0.75, abs=0.02)


def test_start_frames_use_the_videos_own_frame_rate_not_the_guess_passed_in(
    node: ReplaceAudio, ffmpeg: str, tmp_path: Path, video_with_audio: Path
) -> None:
    """The base class passes a guess from r_frame_rate. Frame 24 of a 24 fps video is 1 s, whatever the guess says."""
    audio = _sine(ffmpeg, tmp_path / "new.wav", 0.5)

    cmd = node._build_ffmpeg_command(
        str(video_with_audio), str(tmp_path / "out.mp4"), 60.0, audio_tracks=[(audio, 24)], stretch_audio=False
    )

    assert "adelay=1000:all=1" in cmd[cmd.index("-filter_complex") + 1]


def test_start_frames_need_a_readable_frame_rate(
    node: ReplaceAudio, monkeypatch: pytest.MonkeyPatch, ffmpeg: str, tmp_path: Path, video_with_audio: Path
) -> None:
    audio = _sine(ffmpeg, tmp_path / "new.wav", 0.5)
    unreadable = SimpleNamespace(frame_details=SimpleNamespace(frame_rate=0.0))
    monkeypatch.setattr(
        "griptape_nodes_library.video.replace_audio.extract_video_metadata_structured", lambda _path: unreadable
    )

    with pytest.raises(ValueError, match="Could not read the video's frame rate"):
        _command(node, video_with_audio, [(audio, 24)], tmp_path / "out.mp4")


def test_a_failed_frame_rate_probe_is_not_a_guess(
    node: ReplaceAudio, monkeypatch: pytest.MonkeyPatch, ffmpeg: str, tmp_path: Path, video_with_audio: Path
) -> None:
    audio = _sine(ffmpeg, tmp_path / "new.wav", 0.5)

    def fail(_path: str) -> None:
        msg = "ffprobe failed"
        raise ValueError(msg)

    monkeypatch.setattr("griptape_nodes_library.video.replace_audio.extract_video_metadata_structured", fail)

    with pytest.raises(ValueError, match="ffprobe failed"):
        _command(node, video_with_audio, [(audio, 24)], tmp_path / "out.mp4")
    # Without a start frame the frame rate is not needed, so the failed probe is never reached.
    assert _command(node, video_with_audio, [(audio, 0)], tmp_path / "out.mp4")


def test_stretching_an_item_that_starts_after_the_video_is_refused(
    node: ReplaceAudio, ffmpeg: str, tmp_path: Path, video_with_audio: Path
) -> None:
    audio = _sine(ffmpeg, tmp_path / "new.wav", 1.0)

    with pytest.raises(ValueError, match="Cannot stretch audio 1"):
        _command(node, video_with_audio, [(audio, 48)], tmp_path / "out.mp4", stretch_audio=True)


def test_trimming_mixes_one_input_per_item(
    node: ReplaceAudio, ffmpeg: str, tmp_path: Path, video_with_audio: Path
) -> None:
    audio = _sine(ffmpeg, tmp_path / "new.wav", 5.0)

    cmd = _command(node, video_with_audio, [(audio, 0)], tmp_path / "out.mp4")

    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "amix=inputs=1:duration=longest:normalize=0,apad" in graph
    assert "atempo" not in graph
    assert float(cmd[cmd.index("-t") + 1]) == pytest.approx(VIDEO_SECONDS, abs=DURATION_TOLERANCE)


def test_a_webm_video_runs_to_the_end_of_the_video(
    node: ReplaceAudio, ffmpeg: str, ffprobe: str, tmp_path: Path
) -> None:
    """With -shortest, FFmpeg 7.0 never finished on webm input while the padded audio went on forever."""
    video = tmp_path / "target.webm"
    _make(ffmpeg, video, f"testsrc=size=64x64:rate=24:duration={VIDEO_SECONDS}", extra=("-c:v", "libvpx-vp9"))
    audio = _sine(ffmpeg, tmp_path / "new.wav", 0.5)
    output = tmp_path / "out.webm"

    _run(node, video, [(audio, 0)], output)

    probed = _probe(ffprobe, output)
    assert abs(float(probed["format"]["duration"]) - VIDEO_SECONDS) < DURATION_TOLERANCE
    assert probed["streams"][1]["codec_name"] == "opus"


def test_audio_without_an_audio_track_is_refused(
    node: ReplaceAudio, ffmpeg: str, tmp_path: Path, video_with_audio: Path
) -> None:
    silent = _make(
        ffmpeg,
        tmp_path / "silent.mp4",
        "testsrc=size=32x32:rate=24:duration=1",
        extra=("-c:v", "libx264", "-pix_fmt", "yuv420p"),
    )
    audio = _sine(ffmpeg, tmp_path / "new.wav", 1.0)

    with pytest.raises(ValueError, match="Audio 2 has no audio track"):
        _command(node, video_with_audio, [(audio, 0), (VideoUrlArtifact(str(silent)), 0)], tmp_path / "out.mp4")


def test_the_result_needs_the_video_length(
    node: ReplaceAudio, monkeypatch: pytest.MonkeyPatch, ffmpeg: str, tmp_path: Path, video_with_audio: Path
) -> None:
    audio = _sine(ffmpeg, tmp_path / "new.wav", 1.0)
    monkeypatch.setattr("griptape_nodes_library.video.replace_audio.probe_format_duration", lambda *_a, **_k: None)
    monkeypatch.setattr(node, "_detect_video_properties", lambda *_a: (24.0, (64, 64), 0.0))

    with pytest.raises(ValueError, match="Could not read the video's length"):
        _command(node, video_with_audio, [(audio, 0)], tmp_path / "out.mp4")


def test_stretching_needs_the_audio_length(
    node: ReplaceAudio, monkeypatch: pytest.MonkeyPatch, ffmpeg: str, tmp_path: Path, video_with_audio: Path
) -> None:
    audio = _sine(ffmpeg, tmp_path / "new.wav", 1.0)
    monkeypatch.setattr("griptape_nodes_library.video.replace_audio.probe_audio_track_duration", lambda *_a: None)
    monkeypatch.setattr(node, "_detect_video_properties", lambda *_a: (24.0, (64, 64), VIDEO_SECONDS))

    with pytest.raises(ValueError, match="Cannot stretch audio 1"):
        _command(node, video_with_audio, [(audio, 0)], tmp_path / "out.mp4", stretch_audio=True)


# ---------------------------------------------------------------------------
# The audio list and the start frames that follow it
# ---------------------------------------------------------------------------


def _set_start_frames(node: ReplaceAudio, frames: list[Any]) -> None:
    """Set each start frame row on its own, as the editor does. A whole list written to a driven list replaces its rows."""
    rows = node.get_parameter_by_name("audio_offset").get_child_parameters()  # type: ignore[union-attr]
    for row, value in zip(rows, frames, strict=True):
        node.set_parameter_value(row.name, value)


def test_each_audio_item_gets_a_start_frame_row() -> None:
    node = ReplaceAudio(name="Replace Audio")

    node.set_parameter_value("audio", [AudioUrlArtifact("/a.wav"), AudioUrlArtifact("/b.wav")])

    audio_rows = node.get_parameter_by_name("audio").get_child_parameters()  # type: ignore[union-attr]
    offset_rows = node.get_parameter_by_name("audio_offset").get_child_parameters()  # type: ignore[union-attr]
    assert len(audio_rows) == len(offset_rows) == 2


def test_start_frames_pair_with_their_audio_items() -> None:
    node = ReplaceAudio(name="Replace Audio")
    node.set_parameter_value("audio", [AudioUrlArtifact("/a.wav"), AudioUrlArtifact("/b.wav")])
    _set_start_frames(node, [0, 24])

    tracks = node._audio_tracks()

    assert [(audio.value, offset) for audio, offset in tracks] == [("/a.wav", 0), ("/b.wav", 24)]


def test_an_empty_audio_row_does_not_shift_the_start_frames() -> None:
    node = ReplaceAudio(name="Replace Audio")
    node.set_parameter_value("audio", [AudioUrlArtifact("/a.wav"), AudioUrlArtifact("/b.wav")])
    _set_start_frames(node, [10, 24])
    first_row = node.get_parameter_by_name("audio").get_child_parameters()[0]  # type: ignore[union-attr]
    node.set_parameter_value(first_row.name, None)

    tracks = node._audio_tracks()

    assert [(audio.value, offset) for audio, offset in tracks] == [("/b.wav", 24)]


def test_audio_items_and_start_frame_rows_that_differ_in_number_are_refused() -> None:
    node = ReplaceAudio(name="Replace Audio")
    node.set_parameter_value("audio", [AudioUrlArtifact("/a.wav"), AudioUrlArtifact("/b.wav")])
    node.get_parameter_by_name("audio_offset").remove_last_child_parameter()  # type: ignore[union-attr]

    with pytest.raises(ValueError, match="cannot be matched"):
        node._audio_tracks()
    errors = node._validate_custom_parameters()
    assert errors is not None
    assert "has 2 items but 'Start Frame' has 1 rows" in str(errors[0])


def test_no_audio_item_fails_validation() -> None:
    errors = ReplaceAudio(name="Replace Audio")._validate_custom_parameters()

    assert errors is not None
    assert "audio source is required" in str(errors[0])


@pytest.mark.parametrize(
    ("offset", "message"),
    [(-1, "must be 0 or more"), ("soon", "must be a number of frames")],
    ids=["negative", "not_a_number"],
)
def test_a_bad_start_frame_fails_validation(offset: Any, message: str) -> None:
    node = ReplaceAudio(name="Replace Audio")
    node.set_parameter_value("audio", [AudioUrlArtifact("/a.wav")])
    _set_start_frames(node, [offset])

    errors = node._validate_custom_parameters()

    assert errors is not None
    assert message in str(errors[0])


@pytest.mark.parametrize("audio", [None, {"type": "AudioUrlArtifact", "value": ""}], ids=["none", "empty_value"])
def test_an_audio_input_without_a_location_raises(audio: Any) -> None:
    with pytest.raises(ValueError, match="must reference a file or URL"):
        ReplaceAudio._resolve_audio_location(audio)
