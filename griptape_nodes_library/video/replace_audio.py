from functools import partial
from pathlib import Path
from typing import Any

from griptape.artifacts.audio_url_artifact import AudioUrlArtifact
from griptape_nodes.exe_types.core_types import ParameterGroup, ParameterList, ParameterMode
from griptape_nodes.exe_types.param_types.parameter_bool import ParameterBool
from griptape_nodes.utils.artifact_normalization import normalize_artifact_input

from griptape_nodes_library.media import resolve_media_location, validate_url
from griptape_nodes_library.utils.ffmpeg_filter_graph import FilterGraph, Stream
from griptape_nodes_library.utils.ffmpeg_utils import (
    build_atempo_filter,
    extract_video_metadata_structured,
    probe_audio_track_duration,
    probe_format_duration,
)
from griptape_nodes_library.utils.video_utils import has_media_value
from griptape_nodes_library.video.base_video_processor import BaseVideoProcessor

AUDIO_LIST = "audio"
OFFSET_LIST = "audio_offset"
MILLISECONDS_PER_SECOND = 1000
# Every item is converted to this before the mix, which takes its format from the first item. Without it a mono
# 24 kHz voice-over listed first would turn the whole soundtrack mono and cut it off above 12 kHz.
MIX_FORMAT = "aformat=sample_rates=48000:channel_layouts=stereo"


class ReplaceAudio(BaseVideoProcessor):
    """Replace a video's audio with one or more layered audio tracks. The picture is copied and the length stays the video's."""

    def __init__(self, name: str, metadata: dict[Any, Any] | None = None) -> None:
        super().__init__(name, metadata)

        # The picture is copied rather than re-encoded, so neither setting applies.
        self.hide_parameter_by_name("output_frame_rate")
        self.hide_parameter_by_name("processing_speed")

    def _setup_custom_parameters(self) -> None:
        video_param = self.get_parameter_by_name("video")
        if video_param is not None:
            video_param.tooltip = "The video whose audio is replaced. Its picture is kept as it is."

        self.add_parameter(
            ParameterList(
                name=AUDIO_LIST,
                display_name="Audio (or Video)",
                type="AudioUrlArtifact",
                input_types=["AudioUrlArtifact", "VideoUrlArtifact", "str"],
                item_converters=[partial(normalize_artifact_input, artifact_type=AudioUrlArtifact)],
                default_value=[],
                tooltip=(
                    "The new audio. Each item is an audio file, or a video whose audio track is used. "
                    "Several items are layered on top of each other. Items that arrive as one connected list "
                    "all start with the video. Connect them one to a row to give each a start frame."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"clickable_file_browser": True},
                child_prefix="Audio",
            )
        )
        # Driven by the audio list, so there is always one start frame per audio item, in the same order.
        self.add_parameter(
            ParameterList(
                name=OFFSET_LIST,
                display_name="Start Frame",
                type="int",
                input_types=["int", "float", "str"],
                default_value=[],
                tooltip=(
                    "The frame of the video, counted from 0 at its average frame rate, at which each audio item "
                    "starts. Leave it empty or 0 to start with the video."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                driven_by=AUDIO_LIST,
                child_prefix="Start Frame",
            )
        )

        with ParameterGroup(name="advanced", ui_options={"collapsed": True}) as advanced_group:
            ParameterBool(
                name="stretch_audio",
                default_value=False,
                tooltip=(
                    "Time-stretch each audio item to fit from its start frame to the end of the video, instead of "
                    "trimming it. The pitch is kept. Off, audio that runs past the end of the video is cut off "
                    "and audio that stops short of it is followed by silence."
                ),
            )
        self.add_node_element(advanced_group)

    def _get_processing_description(self) -> str:
        return "replacing audio"

    def _audio_tracks(self) -> list[tuple[Any, int]]:
        """Return each filled audio item with the frame it starts at, in order.

        Raises:
            ValueError: If a start frame is not a whole number of frames, or is negative.
        """
        audio_rows = self.get_parameter_by_name(AUDIO_LIST).get_child_parameters()  # type: ignore[union-attr]
        offset_rows = self.get_parameter_by_name(OFFSET_LIST).get_child_parameters()  # type: ignore[union-attr]
        if audio_rows:
            if len(offset_rows) != len(audio_rows):
                msg = (
                    f"'Audio (or Video)' has {len(audio_rows)} items but 'Start Frame' has {len(offset_rows)} rows, "
                    "so the start frames cannot be matched to their items. Delete the audio items and add them again."
                )
                raise ValueError(msg)
            audio = [self.get_parameter_value(row.name) for row in audio_rows]
            offsets = [self.get_parameter_value(row.name) for row in offset_rows]
        else:
            # A whole list connected to the audio list has no rows, and so no start frames: every item starts
            # with the video.
            audio = self.get_parameter_list_value(AUDIO_LIST)
            offsets = [0] * len(audio)

        return [
            (value, self._to_frames(offset, number))
            for number, (value, offset) in enumerate(zip(audio, offsets, strict=True), start=1)
            if has_media_value(value)
        ]

    @staticmethod
    def _to_frames(offset: Any, number: int) -> int:
        try:
            frames = round(float(offset or 0))
        except (TypeError, ValueError) as e:
            msg = f"The start frame of audio {number} must be a number of frames, got {offset!r}."
            raise ValueError(msg) from e
        if frames < 0:
            msg = f"The start frame of audio {number} must be 0 or more, got {frames}."
            raise ValueError(msg)
        return frames

    @staticmethod
    def _resolve_audio_location(audio: Any) -> str:
        """Return a path or URL FFmpeg can open for an audio source, which may be audio or a video."""
        location = audio.get("value") if isinstance(audio, dict) else getattr(audio, "value", None)
        if not isinstance(location, str) or not location:
            msg = f"'Audio (or Video)' must reference a file or URL, got {type(audio).__name__}."
            raise ValueError(msg)
        return resolve_media_location(location)

    def _video_duration(self, input_url: str, ffprobe_path: str) -> float:
        """Return the video's length in seconds, which sets the length of the result."""
        _, _, duration = self._detect_video_properties(input_url, ffprobe_path)
        # Stream duration is missing from some containers, such as webm. The container's duration then stands in.
        duration = duration or probe_format_duration(ffprobe_path, input_url)
        if not duration:
            msg = "Could not read the video's length, which the result needs."
            raise ValueError(msg)
        return duration

    @staticmethod
    def _frame_rate(input_url: str) -> float:
        """Return the video's playback frame rate, which start frames are counted at.

        The average rate is preferred over the base class's guess from `r_frame_rate`, which can be far above
        the real rate on variable-frame-rate footage. A video whose rate cannot be read fails here, where the base
        class would fall back to 30 fps.
        """
        frame_rate = extract_video_metadata_structured(input_url).frame_details.frame_rate
        if frame_rate <= 0:
            msg = "Could not read the video's frame rate, which the start frames are counted at."
            raise ValueError(msg)
        return frame_rate

    def _build_ffmpeg_command(self, input_url: str, output_path: str, input_frame_rate: float, **kwargs) -> list[str]:  # noqa: ARG002
        ffmpeg_path, ffprobe_path = self._get_ffmpeg_paths()
        video_duration = self._video_duration(input_url, ffprobe_path)
        # The probe is only needed, and only allowed to fail the run, when an item starts after the video does.
        frame_rate = self._frame_rate(input_url) if any(offset for _, offset in kwargs["audio_tracks"]) else None

        audio_inputs: list[str] = []
        graph = FilterGraph()
        tracks: list[Stream] = []
        for number, (audio, offset_frames) in enumerate(kwargs["audio_tracks"], start=1):
            audio_url = self._resolve_audio_location(audio)
            if not validate_url(audio_url):
                msg = f"The audio URL is invalid or unsafe: {audio_url}"
                raise ValueError(msg)
            if not self._detect_audio_stream(audio_url, ffprobe_path):
                msg = f"Audio {number} has no audio track."
                raise ValueError(msg)

            start_seconds = offset_frames / frame_rate if frame_rate else 0.0
            filters: list[str] = []
            if kwargs.get("stretch_audio"):
                room = video_duration - start_seconds
                audio_duration = probe_audio_track_duration(ffprobe_path, audio_url)
                if room <= 0 or not audio_duration:
                    msg = f"Cannot stretch audio {number}: it starts at or after the end of the video, or its length is unreadable."
                    raise ValueError(msg)
                filters.append(build_atempo_filter(audio_duration / room))
            if offset_frames:
                filters.append(f"adelay={round(start_seconds * MILLISECONDS_PER_SECOND)}:all=1")

            filters.append(MIX_FORMAT)

            audio_inputs += ["-i", audio_url]
            # Input 0 is the video, so the audio items are inputs 1 and up.
            tracks.append(graph.chain(Stream(f"{number}:a:0"), filters, f"track_{number}"))

        # normalize=0 keeps each item at its own level. apad extends audio that falls short of the video and -t
        # ends the output at the video's end, which trims audio that runs long. -shortest does the same job but
        # never ends on webm or mkv input with FFmpeg 7.0.
        mixed = graph.chain(tracks, [f"amix=inputs={len(tracks)}:duration=longest:normalize=0", "apad"], "mixed")

        # WebM only holds Opus or Vorbis audio. Every other container the video nodes write takes AAC.
        audio_codec = "libopus" if Path(output_path).suffix.lower() == ".webm" else "aac"

        return [
            ffmpeg_path,
            "-i",
            input_url,
            *audio_inputs,
            "-filter_complex",
            graph.render(),
            "-map",
            "0:v:0",
            "-map",
            mixed.pad,
            "-c:v",
            "copy",
            "-c:a",
            audio_codec,
            "-b:a",
            "192k",
            "-t",
            str(video_duration),
            "-movflags",
            "+faststart",
            "-y",
            output_path,
        ]

    def _process_video(self, input_url: str, output_path: str, **kwargs) -> None:
        """Check the engine allows reading each audio source, then process as usual."""
        for audio, _ in kwargs["audio_tracks"]:
            self._check_read_codec_permission(self._resolve_audio_location(audio))
        super()._process_video(input_url, output_path, **kwargs)

    def _validate_custom_parameters(self) -> list[Exception] | None:
        try:
            tracks = self._audio_tracks()
        except ValueError as e:
            return [e]
        if tracks:
            return None
        msg = "An audio source is required. Connect audio or a video to 'Audio (or Video)'."
        return [ValueError(msg)]

    def _get_custom_parameters(self) -> dict[str, Any]:
        return {
            "audio_tracks": self._audio_tracks(),
            "stretch_audio": self.get_parameter_value("stretch_audio"),
        }

    def _get_output_suffix(self, **kwargs) -> str:  # noqa: ARG002
        return "_replaced_audio"
