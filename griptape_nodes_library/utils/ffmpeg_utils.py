"""FFmpeg utility functions for cross-platform executable path resolution."""

import json
import logging
import math
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import static_ffmpeg.run  # type: ignore[import-untyped]

logger = logging.getLogger("griptape_nodes")

DEFAULT_FRAME_RATE = 24.0
# NTSC rates are exactly 30000/1001 and 60000/1001; ffprobe may round them (e.g. 2997/100).
# Kept well under the 0.03 gap to 30 and 60 so true 30/60 fps video is never treated as NTSC.
NTSC_RATE_30FPS = 30000 / 1001
NTSC_RATE_60FPS = 60000 / 1001
NTSC_RATE_TOLERANCE = 0.005
MIN_SEGMENT_DURATION_FOR_STREAM_COPY = 2.0  # seconds — below this stream copy is unreliable


class FfmpegPaths(NamedTuple):
    ffmpeg: str
    ffprobe: str


class VideoProperties(NamedTuple):
    frame_rate: float
    drop_frame: bool
    duration: float


@dataclass
class FileDetails:
    """File-level metadata with guaranteed and optional fields."""

    codec_name: str
    codec_type: str  # Always "video" for video streams

    optional_duration: float | None = None
    optional_bit_rate: int | None = None
    optional_codec_long_name: str | None = None
    optional_profile: str | None = None
    optional_level: int | None = None
    optional_pixel_format: str | None = None
    optional_file_size: int | None = None
    optional_format_name: str | None = None
    # The video stream's own duration, and the container's, kept apart. `optional_duration` is the first of the
    # two that is known, which for a file whose video stream has no duration (Matroska) is the container's: the
    # longest stream's, often the audio.
    # The stream value is its `duration`, else a `DURATION`-style tag, which is where Matroska keeps it.
    optional_stream_duration: float | None = None
    # True when `optional_stream_duration` came from a `DURATION` tag rather than the stream's own `duration`.
    # Tags are written by muxers that disagree about what they hold, so it is an estimate.
    optional_stream_duration_from_tag: bool | None = None
    optional_format_duration: float | None = None
    # How many streams the container holds, of every kind.
    optional_stream_count: int | None = None


@dataclass
class Dimensions:
    """Dimension-related metadata with guaranteed and optional fields."""

    width: int
    height: int
    aspect_ratio_decimal: float
    aspect_ratio_string: str

    optional_coded_width: int | None = None
    optional_coded_height: int | None = None
    optional_sample_aspect_ratio: str | None = None
    optional_display_aspect_ratio: str | None = None
    # Whether a display matrix turns the stream a quarter turn, so `width` and `height` are the wrong way round
    # for a player. See `is_quarter_turned`.
    optional_quarter_turned: bool | None = None


@dataclass
class ColorDetails:
    """Color and visual quality metadata."""

    optional_color_space: str | None = None
    optional_color_transfer: str | None = None
    optional_color_primaries: str | None = None
    optional_chroma_location: str | None = None
    optional_field_order: str | None = None


@dataclass
class FrameDetails:
    """Frame rate and timing metadata with guaranteed and optional fields."""

    r_frame_rate: str  # Raw fraction string like "30/1"
    avg_frame_rate: str
    time_base: str
    frame_rate: float  # Selected playback rate (avg_frame_rate preferred, r_frame_rate or nb_frames/duration fallback)

    optional_nb_frames: int | None = None
    optional_start_time: float | None = None


@dataclass
class VideoMetadata:
    """Container for all video metadata categories."""

    file_details: FileDetails
    dimensions: Dimensions
    color_details: ColorDetails
    frame_details: FrameDetails


def _resolve_executables() -> tuple[str, str]:
    try:
        return static_ffmpeg.run.get_or_fetch_platform_executables_else_raise()
    except (FileNotFoundError, OSError, ImportError) as e:
        msg = f"FFmpeg/FFprobe not found. Please ensure static-ffmpeg is properly installed. Error: {e!s}"
        raise RuntimeError(msg) from e


def get_ffmpeg_path() -> str:
    """Return the path to the ffmpeg executable."""
    return _resolve_executables()[0]


def get_ffprobe_path() -> str:
    """Return the path to the ffprobe executable."""
    return _resolve_executables()[1]


def get_ffmpeg_paths() -> FfmpegPaths:
    """Return both ffmpeg and ffprobe executable paths in a single call."""
    return FfmpegPaths(*_resolve_executables())


def describe_ffmpeg_failure(e: Exception) -> str:
    """Return the best available reason for a failed ffmpeg/ffprobe subprocess.

    ffmpeg and ffprobe explain themselves on stderr, so that text is the reason when it
    is present. `CalledProcessError.__str__` reports only the exit status, so falling
    back to it keeps a failure with no diagnostics from being reported as an empty
    reason. Probe commands must run at `-v error` or louder for stderr to hold anything.
    """
    stderr = getattr(e, "stderr", None)
    if stderr:
        return str(stderr).strip()
    return str(e)


def run_ffmpeg_cmd(
    cmd: list[str],
    *,
    log: Callable[[str], None] | None = None,
    timeout: int = 300,
) -> None:
    """Run an ffmpeg command with standard error handling and optional logging."""
    if log:
        log(f"Running ffmpeg command: {' '.join(cmd)}\n")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=timeout)  # noqa: S603
        if result.stderr and log:
            log(f"FFmpeg stderr: {result.stderr}\n")
    except subprocess.TimeoutExpired as e:
        error_msg = f"FFmpeg timed out after {timeout}s"
        if log:
            log(f"ERROR: {error_msg}\n")
        raise ValueError(error_msg) from e
    except subprocess.CalledProcessError as e:
        error_msg = f"FFmpeg error: {describe_ffmpeg_failure(e)}"
        if log:
            log(f"ERROR: {error_msg}\n")
        raise ValueError(error_msg) from e


def detect_video_properties(
    input_url: str,
    ffprobe_path: str,
    *,
    log: Callable[[str], None] | None = None,
) -> VideoProperties:
    """Return VideoProperties(frame_rate, drop_frame, duration) for a video via ffprobe.

    Falls back to VideoProperties(24.0, False, 0.0) if ffprobe fails to run, logging a
    warning via `log`. Raises ValueError if ffprobe succeeds but finds no video streams.
    """
    _DEFAULTS = VideoProperties(DEFAULT_FRAME_RATE, False, 0.0)
    _DEFAULT_MSG = f"{DEFAULT_FRAME_RATE} fps, non-drop-frame, duration 0.0s"

    cmd = [
        ffprobe_path,
        # "error" rather than "quiet" so the warning below can report why the probe
        # failed; ffprobe keeps its JSON on stdout and its diagnostics on stderr.
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        "-select_streams",
        "v:0",
        input_url,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)  # noqa: S603
        data = json.loads(result.stdout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError, OSError) as e:
        if log:
            log(
                f"WARNING: Could not detect video properties for {input_url!r} ({describe_ffmpeg_failure(e)}) — using defaults: {_DEFAULT_MSG}. Timecode/frame-range calculations may be inaccurate.\n"
            )
        return _DEFAULTS

    if not data.get("streams"):
        msg = f"Attempted to detect video properties for {input_url!r}. Failed because ffprobe found no video streams — the file may not be a valid video or may be corrupt."
        raise ValueError(msg)

    stream = data["streams"][0]
    frame_rate = parse_fraction_string(stream.get("r_frame_rate", "24/1")) or DEFAULT_FRAME_RATE

    drop_frame = any(
        abs(frame_rate - ntsc_rate) < NTSC_RATE_TOLERANCE for ntsc_rate in (NTSC_RATE_30FPS, NTSC_RATE_60FPS)
    )

    duration = 0.0
    if "format" in data and "duration" in data["format"]:
        duration = float(data["format"]["duration"])
    elif "duration" in stream:
        duration = float(stream["duration"])

    return VideoProperties(frame_rate, drop_frame, duration)


def seconds_to_ts(sec: float) -> str:
    """Return HH:MM:SS.ffffff for ffmpeg.

    Microsecond precision keeps a cut on a frame boundary even when frame times aren't
    whole milliseconds (e.g. frame 2 at 30 fps is 0.0666…s). Rounded to the millisecond,
    the cut can land past its frame and drop or add a frame at either end.
    """
    total_us = round(max(sec, 0) * 1_000_000)
    whole, us = divmod(total_us, 1_000_000)
    h = whole // 3600
    m = (whole % 3600) // 60
    s = whole % 60
    return f"{h:02d}:{m:02d}:{s:02d}.{us:06d}"


def parse_fraction_string(fraction_str: str) -> float:
    """Parse ffprobe fraction string like '30/1' or '30000/1001' to float. Returns 0.0 when it is unusable."""
    if not fraction_str or fraction_str == "0/0":
        return 0.0
    try:
        parts = fraction_str.split("/")
        if len(parts) == 2:  # noqa: PLR2004
            numerator = float(parts[0])
            denominator = float(parts[1])
            if denominator != 0:
                return numerator / denominator
    except (ValueError, ZeroDivisionError):
        pass
    return 0.0


def parse_sample_aspect_ratio(value: str | None) -> float:
    """Parse ffprobe's pixel aspect ratio ("4:3", or "4/3") to a number.

    Returns 1.0, a square pixel, when the stream doesn't say: ffprobe writes "0:1" or "N/A" then, and a
    missing or malformed value reads the same way.
    """
    if not isinstance(value, str):
        return 1.0
    numerator, _, denominator = value.replace("/", ":").partition(":")
    try:
        ratio = float(numerator) / float(denominator)
    except (ValueError, ZeroDivisionError):
        return 1.0
    return ratio if ratio > 0 else 1.0


def _parse_clock_seconds(value: str) -> float | None:
    """Parse a "HH:MM:SS.nnnnnnnnn" clock string, as Matroska writes durations, to seconds.

    Returns None, and logs a warning, for anything malformed, non-finite or too large to hold.
    """
    try:
        parts = value.split(":")
        # A sign makes no sense in a clock time, and `int("-00")` would hide it.
        if any(part.strip().startswith(("-", "+")) for part in parts):
            raise ValueError(value)  # noqa: TRY301
        hours, minutes, seconds = parts
        total = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    except (ValueError, OverflowError):
        logger.warning("Ignoring a duration tag that is not a usable clock time: %r", value[:64])
        return None
    if not math.isfinite(total):
        logger.warning("Ignoring a duration tag that is not a finite clock time: %r", value[:64])
        return None
    return total


def _duration_tag_seconds(tags: dict) -> float | None:
    """Return the first usable positive duration among the stream's duration tags, in seconds.

    Only `DURATION` and its language-tagged forms (`DURATION-eng`) count, with the plain `DURATION` first
    whatever the order of the tags. Other tags that merely start with "duration", such as `DURATION_NOTE`,
    are not durations. A value that is not a string is ignored.
    """
    plain: list[Any] = []
    localised: list[Any] = []
    for key, value in tags.items():
        name = str(key).lower()
        if name == "duration":
            plain.append(value)
        elif name.startswith("duration-"):
            localised.append(value)
    for value in [*plain, *localised]:
        if not isinstance(value, str):
            continue
        seconds = _parse_clock_seconds(value)
        if seconds is not None and seconds > 0:
            return seconds
    return None


def parse_stream_duration(video_stream: dict) -> tuple[float | None, bool]:
    """Return a stream's own positive duration in seconds (or None), and whether it came from a tag.

    Read from the stream's `duration`, else from a `DURATION` tag, which is where Matroska keeps it. Some
    muxers write the stream's end timestamp there, so the stream's start time is taken off it.
    """
    duration = _safe_float(video_stream.get("duration"))
    if duration is not None and duration > 0:
        return duration, False
    tags = video_stream.get("tags")
    if not isinstance(tags, dict):
        return None, False
    seconds = _duration_tag_seconds(tags)
    if seconds is None:
        return None, False
    start_time = _safe_float(video_stream.get("start_time"))
    if start_time is not None and math.isfinite(start_time) and 0 < start_time < seconds:
        seconds -= start_time
    return seconds, True


def _safe_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def _safe_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _calculate_aspect_ratio_string(width: int, height: int) -> str:
    divisor = math.gcd(width, height)
    return f"{width // divisor}:{height // divisor}"


def _parse_file_details(video_stream: dict, fmt: dict) -> FileDetails:
    stream_duration = _safe_float(video_stream.get("duration"))
    format_duration = _safe_float(fmt.get("duration"))
    own_duration, duration_from_tag = parse_stream_duration(video_stream)
    return FileDetails(
        codec_name=video_stream["codec_name"],
        codec_type=video_stream["codec_type"],
        optional_duration=stream_duration or format_duration,
        optional_bit_rate=_safe_int(video_stream.get("bit_rate")),
        optional_codec_long_name=video_stream.get("codec_long_name"),
        optional_profile=video_stream.get("profile"),
        optional_level=_safe_int(video_stream.get("level")),
        optional_pixel_format=video_stream.get("pix_fmt"),
        optional_file_size=_safe_int(fmt.get("size")),
        optional_format_name=fmt.get("format_name"),
        optional_stream_duration=own_duration,
        optional_stream_duration_from_tag=duration_from_tag,
        optional_format_duration=format_duration,
        optional_stream_count=_safe_int(fmt.get("nb_streams")),
    )


def _parse_dimensions(  # noqa: PLR0913
    video_stream: dict,
    width: int,
    height: int,
    aspect_ratio_string: str,
    aspect_ratio_decimal: float,
    *,
    quarter_turned: bool,
) -> Dimensions:
    return Dimensions(
        width=width,
        height=height,
        aspect_ratio_decimal=aspect_ratio_decimal,
        aspect_ratio_string=aspect_ratio_string,
        optional_coded_width=_safe_int(video_stream.get("coded_width")),
        optional_coded_height=_safe_int(video_stream.get("coded_height")),
        optional_sample_aspect_ratio=video_stream.get("sample_aspect_ratio"),
        optional_display_aspect_ratio=video_stream.get("display_aspect_ratio"),
        optional_quarter_turned=quarter_turned,
    )


def _parse_color_details(video_stream: dict) -> ColorDetails:
    return ColorDetails(
        optional_color_space=video_stream.get("color_space"),
        optional_color_transfer=video_stream.get("color_transfer"),
        optional_color_primaries=video_stream.get("color_primaries"),
        optional_chroma_location=video_stream.get("chroma_location"),
        optional_field_order=video_stream.get("field_order"),
    )


def _select_frame_rate(video_stream: dict) -> float:
    """Determine playback frame rate from ffprobe stream data.

    FFmpeg's avformat.h documents r_frame_rate as the lowest rate at which all
    timestamps can be represented exactly and explicitly notes it is "just a guess".
    avg_frame_rate is the actual average playback rate and is preferred. Falls back to
    r_frame_rate when avg is unset ("0/0"), then to nb_frames/duration as a last resort.
    """
    avg_parsed = parse_fraction_string(video_stream.get("avg_frame_rate", ""))
    if avg_parsed > 0.0:
        return avg_parsed

    r_parsed = parse_fraction_string(video_stream.get("r_frame_rate", ""))
    if r_parsed > 0.0:
        return r_parsed

    nb_frames = _safe_int(video_stream.get("nb_frames"))
    duration = _safe_float(video_stream.get("duration"))
    if nb_frames is not None and nb_frames > 0 and duration is not None and duration > 0:
        return nb_frames / duration

    return 0.0


def _parse_frame_details(video_stream: dict) -> FrameDetails:
    return FrameDetails(
        r_frame_rate=video_stream["r_frame_rate"],
        avg_frame_rate=video_stream["avg_frame_rate"],
        time_base=video_stream["time_base"],
        frame_rate=_select_frame_rate(video_stream),
        optional_nb_frames=_safe_int(video_stream.get("nb_frames")),
        optional_start_time=_safe_float(video_stream.get("start_time")),
    )


def extract_video_metadata_structured(video_path: str) -> VideoMetadata:
    """Extract structured video metadata from a local file via ffprobe.

    Raises ValueError on any ffprobe failure so callers can decide how to surface errors.
    """
    ffprobe_path = get_ffprobe_path()

    cmd = [
        ffprobe_path,
        # "error" rather than "quiet": ffprobe writes its JSON to stdout and its
        # diagnostics to stderr, so keeping errors enabled leaves the parsed output
        # untouched while giving the failure paths below an actual reason to report.
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        "-select_streams",
        "v:0",
        video_path,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)  # noqa: S603
    except subprocess.TimeoutExpired as e:
        msg = f"When attempting to extract video metadata for {video_path!r}, ffprobe operation timed out: {e}"
        raise ValueError(msg) from e
    except subprocess.CalledProcessError as e:
        msg = f"When attempting to extract video metadata for {video_path!r}, ffprobe failed: {describe_ffmpeg_failure(e)}"
        raise ValueError(msg) from e

    try:
        probe_data = json.loads(result.stdout)
    except json.JSONDecodeError as e:
        msg = f"When attempting to extract video metadata, ffprobe returned invalid JSON: {e}"
        raise ValueError(msg) from e

    return parse_video_metadata(probe_data)


def parse_video_metadata(probe_data: dict[str, Any]) -> VideoMetadata:
    """Build structured video metadata from ffprobe's JSON (`-show_streams -show_format`, first video stream).

    Raises ValueError when the output has no video stream or lacks a required field.
    """
    streams = probe_data.get("streams", [])
    if not streams:
        msg = "When attempting to extract video metadata, no video streams found in file"
        raise ValueError(msg)

    video_stream = streams[0]
    fmt = probe_data.get("format", {})

    try:
        width = video_stream["width"]
        height = video_stream["height"]
    except KeyError as e:
        msg = f"When attempting to extract video metadata, required field missing from ffprobe output: {e}"
        raise ValueError(msg) from e

    aspect_ratio_string = video_stream.get("display_aspect_ratio") or _calculate_aspect_ratio_string(width, height)
    # ffprobe's display_aspect_ratio describes the stored frame, so it turns with the dimensions.
    quarter_turned = is_quarter_turned(video_stream)
    if quarter_turned:
        width, height = height, width
        aspect_ratio_string = ":".join(reversed(aspect_ratio_string.split(":")))
    aspect_ratio_decimal = width / height

    return VideoMetadata(
        file_details=_parse_file_details(video_stream, fmt),
        dimensions=_parse_dimensions(
            video_stream, width, height, aspect_ratio_string, aspect_ratio_decimal, quarter_turned=quarter_turned
        ),
        color_details=_parse_color_details(video_stream),
        frame_details=_parse_frame_details(video_stream),
    )


def video_metadata_to_player_dict(metadata: VideoMetadata, video_path: str) -> dict[str, Any]:
    """Map a VideoMetadata struct to the flat dict the video player details view expects."""
    meta: dict[str, Any] = {
        "width": metadata.dimensions.width,
        "height": metadata.dimensions.height,
        "codec": metadata.file_details.codec_name,
    }

    frame_rate = metadata.frame_details.frame_rate
    if frame_rate:
        meta["frame_rate"] = frame_rate

    if metadata.file_details.optional_file_size is not None:
        meta["file_size"] = metadata.file_details.optional_file_size
    else:
        try:
            meta["file_size"] = os.path.getsize(video_path)
        except OSError:
            pass

    # "mp4,mov,m4a,3gp,…" — take the first token as the canonical format name.
    if metadata.file_details.optional_format_name:
        meta["format"] = metadata.file_details.optional_format_name.split(",")[0]

    if metadata.color_details.optional_color_space:
        meta["color_space"] = metadata.color_details.optional_color_space

    if metadata.file_details.optional_duration is not None:
        meta["duration_seconds"] = metadata.file_details.optional_duration

    return meta


def extract_video_player_metadata(video_path: str) -> dict[str, Any]:
    """Extract video metadata in the shape expected by the video player details view.

    Never raises — returns {} on any failure so callers can always attach the result
    to an artifact unconditionally.
    """
    try:
        metadata = extract_video_metadata_structured(video_path)
        return video_metadata_to_player_dict(metadata, video_path)
    except Exception:
        return {}


def build_video_segment_cmd(
    ffmpeg_path: str,
    input_path: str,
    start_sec: float,
    end_sec: float,
    output_path: str,
    *,
    frame_accurate: bool = False,
) -> list[str]:
    """Build an ffmpeg command to extract a video segment.

    Uses stream copy with fast seek (pre-input -ss/-to) for segments starting at 0
    with sufficient duration. Uses re-encoding with accurate seek (post-input) otherwise.

    Stream copy requires fast seek — post-input accurate seek with -c copy silently
    drops video frames for many codecs/containers (e.g. H.264 in MOV/MP4).
    Data streams like timecode tracks (tmcd) are excluded since MP4 doesn't support them.

    Stream copy also cuts on decode-order (DTS) packet boundaries, not presentation-order
    (PTS): on B-frame-encoded sources this pulls in extra trailing frames past the
    requested cutoff, one per frame of B-frame reorder depth. Pass frame_accurate=True
    (e.g. for frame-range trims where an exact frame count is required) to always use the
    re-encode path, which is immune to this.
    """
    ss = seconds_to_ts(start_sec)
    to = seconds_to_ts(end_sec)
    duration = end_sec - start_sec

    base = [ffmpeg_path, "-hide_banner", "-y"]
    maps = ["-map", "0:v", "-map", "0:a?"]
    tail = ["-movflags", "+faststart", output_path]

    if not frame_accurate and duration >= MIN_SEGMENT_DURATION_FOR_STREAM_COPY and start_sec < 1e-5:
        return base + ["-ss", ss, "-to", to, "-i", input_path] + maps + ["-c", "copy"] + tail

    return (
        base
        + ["-i", input_path, "-ss", ss, "-to", to]
        + maps
        + ["-c:v", "libx264", "-crf", "18", "-preset", "medium", "-c:a", "aac", "-b:a", "192k"]
        + tail
    )


_SIDEWAYS_ROTATIONS = (90, 270)


def display_rotation(video_stream: dict[str, Any]) -> int:
    """The rotation players apply to a stream, to the nearest quarter turn: 0, 90, 180, or 270.

    Rounding absorbs the float noise a display matrix can carry. Older ffprobe builds report
    the rotation as a `rotate` tag instead of side data.
    """
    rotations = [side_data.get("rotation") for side_data in video_stream.get("side_data_list") or []]
    rotations.append((video_stream.get("tags") or {}).get("rotate"))
    for raw_rotation in rotations:
        try:
            return round(float(raw_rotation) / 90) % 4 * 90
        except (TypeError, ValueError, OverflowError):
            continue
    return 0


def is_quarter_turned(video_stream: dict[str, Any]) -> bool:
    """Whether a display rotation turns the stream onto its side.

    Phone footage is commonly stored landscape with a 90 or 270 degree rotation that
    players apply, so the stored `width`/`height` describe a portrait video the wrong
    way round. Only quarter turns swap the two; 180 leaves the orientation alone.
    """
    return display_rotation(video_stream) in _SIDEWAYS_ROTATIONS


# One atempo filter only accepts factors in this range, so larger changes are chained.
ATEMPO_MIN_SPEED = 0.5
ATEMPO_MAX_SPEED = 2.0


def build_atempo_filter(speed: float) -> str:
    """Chain atempo filters, each within 0.5 to 2.0, whose product is the requested speed."""
    factors = []
    remaining = speed
    while remaining > ATEMPO_MAX_SPEED:
        factors.append(ATEMPO_MAX_SPEED)
        remaining /= ATEMPO_MAX_SPEED
    while remaining < ATEMPO_MIN_SPEED:
        factors.append(ATEMPO_MIN_SPEED)
        remaining /= ATEMPO_MIN_SPEED
    factors.append(remaining)
    return ",".join(f"atempo={factor}" for factor in factors)


PROBE_TIMEOUT_SECONDS = 60


def probe_format_duration(
    ffprobe_path: str, input_path: str, *, timeout: float = PROBE_TIMEOUT_SECONDS
) -> float | None:
    """Return the length in seconds of a file or URL as its container reports it, or None when ffprobe cannot tell.

    This is the whole file's length. A video's container can outlast its audio, so use
    `probe_audio_track_duration` for the audio alone. None also covers an ffprobe that takes longer than `timeout`.
    """
    cmd = [ffprobe_path, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", input_path]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=timeout)  # noqa: S603
        return float(result.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def probe_audio_track_duration(ffprobe_path: str, audio_url: str) -> float | None:
    """Return the length in seconds of the first audio track, or None when ffprobe cannot tell.

    A video's container can outlast its audio, so the track's own length comes first: its duration, else
    the `DURATION` tag that webm and mkv keep it in. The container's length stands in only when the
    track gives neither.
    """
    cmd = [
        ffprobe_path,
        *("-v", "error", "-select_streams", "a:0"),
        *("-show_entries", "stream=duration,start_time:stream_tags=DURATION:format=duration"),
        *("-of", "json"),
        audio_url,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=PROBE_TIMEOUT_SECONDS)  # noqa: S603
        probed = json.loads(result.stdout)
        track_seconds, _ = parse_stream_duration((probed.get("streams") or [{}])[0])
        return track_seconds or float(probed["format"]["duration"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        return None
