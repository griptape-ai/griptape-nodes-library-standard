import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

# static_ffmpeg is dynamically installed by the library loader at runtime
# into the library's own virtual environment, but not available during type checking
import static_ffmpeg.run  # type: ignore[import-untyped]
from griptape.artifacts.video_url_artifact import VideoUrlArtifact
from griptape_nodes.exe_types.core_types import Parameter, ParameterGroup, ParameterMode
from griptape_nodes.exe_types.node_types import AsyncResult, SuccessFailureNode
from griptape_nodes.exe_types.param_components.project_file_parameter import ProjectFileParameter
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.exe_types.param_types.parameter_video import ParameterVideo
from griptape_nodes.files.file import File
from griptape_nodes.retained_mode.events.artifact_events import (
    CheckArtifactReadPermissionRequest,
    CheckArtifactReadPermissionResultSuccess,
)
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes
from griptape_nodes.traits.options import Options

from griptape_nodes_library.image.image_preview import ImagePreviewMixin
from griptape_nodes_library.utils.ffmpeg_utils import describe_ffmpeg_failure
from griptape_nodes_library.utils.file_utils import generate_filename
from griptape_nodes_library.utils.video_utils import (
    detect_video_format,
    dict_to_video_url_artifact,
    to_video_artifact,
    validate_url,
)


class BaseVideoProcessor(ImagePreviewMixin, SuccessFailureNode, ABC):
    """Base class for video processing nodes with common functionality."""

    # Default video properties constants
    DEFAULT_FRAME_RATE = 30.0
    DEFAULT_WIDTH = 1920
    DEFAULT_HEIGHT = 1080
    DEFAULT_DURATION = 0.0

    # Common frame rate options for different platforms
    FRAME_RATE_OPTIONS: ClassVar[dict[str, str]] = {
        "auto": "Auto (use input frame rate)",
        "24": "24 fps (Film)",
        "25": "25 fps (PAL)",
        "29.97": "29.97 fps (NTSC)",
        "30": "30 fps (YouTube, Web)",
        "50": "50 fps (PAL HD)",
        "59.94": "59.94 fps (NTSC HD)",
        "60": "60 fps (YouTube, Web HD)",
    }

    # Frame rate tolerance for comparison (in fps)
    FRAME_RATE_TOLERANCE: ClassVar[float] = 0.01

    # A subclass that names a PREVIEW_OPERATION previews it on a frame of the video it can scrub through
    PREVIEW_IMAGES: ClassVar[dict[str, str]] = {"video": "video_url"}

    def __init__(self, name: str, metadata: dict[Any, Any] | None = None) -> None:
        super().__init__(name, metadata)
        self.add_parameter(
            ParameterVideo(
                name="video",
                tooltip="The video to process",
                clickable_file_browser=True,
                ui_options={
                    "expander": True,
                    "display_name": "Video or Path to Video",
                },
                converters=[self._convert_video_input],
            )
        )

        self._add_preview_parameter()

        self._setup_custom_parameters()

        # Add frame rate parameter
        frame_rate_param = ParameterString(
            name="output_frame_rate",
            default_value="auto",
            tooltip="Output frame rate. Choose 'auto' to preserve input frame rate, or select a specific rate for your target platform.",
        )
        frame_rate_param.add_trait(Options(choices=list(self.FRAME_RATE_OPTIONS.keys())))
        self.add_parameter(frame_rate_param)

        # Add processing speed parameter
        speed_param = ParameterString(
            name="processing_speed",
            default_value="balanced",
            tooltip="Processing speed vs quality trade-off",
        )
        speed_param.add_trait(Options(choices=["fast", "balanced", "quality"]))
        self.add_parameter(speed_param)

        self._register_primary_output_parameter()

        self._setup_output_file_parameter()

        self._setup_logging_group()

        # Add status parameters using the helper method
        self._create_status_parameters(
            result_details_tooltip="Details about the video processing operation result",
            result_details_placeholder="Details on the processing attempt will be presented here.",
        )

    @abstractmethod
    def _setup_custom_parameters(self) -> None:
        """Setup custom parameters specific to this video processor. Override in subclasses."""

    def _register_primary_output_parameter(self) -> None:
        """Register the main output artifact (video, audio, image, etc.) before the project file path."""
        self.add_parameter(
            ParameterVideo(
                name="output",
                allowed_modes={ParameterMode.OUTPUT},
                tooltip="The processed video",
                ui_options={"pulse_on_run": True, "expander": True, "display_name": "Processed Video"},
            )
        )

    def _setup_output_file_parameter(self) -> None:
        """Add the project file path that _save_video_artifact writes to."""
        self._output_file = ProjectFileParameter(
            node=self,
            name="output_file",
            default_filename=self._get_output_file_default_filename(),
        )
        self._output_file.add_parameter()

    @staticmethod
    def _swap_filename_extension(filename: Any, new_extension: str) -> str:
        if not isinstance(filename, str) or not filename:
            return f"output.{new_extension}"
        path = Path(filename)
        return str(path.with_suffix(f".{new_extension}"))

    def _get_output_file_default_filename(self) -> str:
        """Default filename for the project file save path; subclasses may set OUTPUT_FILE_DEFAULT_FILENAME."""
        candidate = getattr(type(self), "OUTPUT_FILE_DEFAULT_FILENAME", None)
        if isinstance(candidate, str) and candidate:
            return candidate
        return "output.mp4"

    @abstractmethod
    def _get_processing_description(self) -> str:
        """Get a description of what this processor does. Override in subclasses."""

    @abstractmethod
    def _build_ffmpeg_command(self, input_url: str, output_path: str, input_frame_rate: float, **kwargs) -> list[str]:
        """Build the FFmpeg command for this processor. Override in subclasses."""

    def _setup_logging_group(self) -> None:
        """Setup the common logging parameter group."""
        with ParameterGroup(name="Logs") as logs_group:
            Parameter(
                name="logs",
                type="str",
                tooltip="Displays processing logs and detailed events if enabled.",
                ui_options={"multiline": True, "placeholder_text": "Logs"},
                allowed_modes={ParameterMode.OUTPUT},
            )
        logs_group.ui_options = {"hide": True}  # Hide the logs group by default
        self.add_node_element(logs_group)

    def _get_ffmpeg_paths(self) -> tuple[str, str]:
        """Get FFmpeg and FFprobe executable paths."""
        try:
            ffmpeg_path, ffprobe_path = static_ffmpeg.run.get_or_fetch_platform_executables_else_raise()
            return ffmpeg_path, ffprobe_path  # noqa: TRY300
        except Exception as e:
            error_msg = f"FFmpeg not found. Please ensure static-ffmpeg is properly installed. Error: {e!s}"
            raise ValueError(error_msg) from e

    def _get_processing_speed_settings(self) -> tuple[str, str, int]:
        """Get FFmpeg settings based on processing speed preference."""
        speed = self.get_parameter_value("processing_speed") or "balanced"

        if speed == "fast":
            return "ultrafast", "yuv420p", 30  # Fastest encoding, lower quality
        if speed == "quality":
            return "slow", "yuv420p", 18  # Slowest encoding, highest quality
        # balanced
        return "medium", "yuv420p", 23  # Balanced speed and quality

    def _get_frame_rate_filter(self, input_frame_rate: float) -> str:
        """Get frame rate filter based on output frame rate setting."""
        output_frame_rate = self.get_parameter_value("output_frame_rate") or "auto"

        if output_frame_rate == "auto":
            return ""  # No frame rate conversion needed

        # Convert string to float
        target_fps = float(output_frame_rate)

        # If target is same as input (within tolerance), no conversion needed
        if abs(target_fps - input_frame_rate) < self.FRAME_RATE_TOLERANCE:
            return ""

        # Return fps filter for frame rate conversion
        return f"fps=fps={target_fps}:round=up"

    def _combine_video_filters(self, custom_filter: str, input_frame_rate: float) -> str:
        """Combine custom video filter with frame rate filter if needed."""
        frame_rate_filter = self._get_frame_rate_filter(input_frame_rate)

        if not frame_rate_filter:
            return custom_filter

        if not custom_filter or custom_filter == "null":
            return frame_rate_filter

        # Combine filters with comma separator
        return f"{custom_filter},{frame_rate_filter}"

    def _detect_video_properties(self, input_url: str, ffprobe_path: str) -> tuple[float, tuple[int, int], float]:
        """Detect video frame rate, resolution, and duration."""
        try:
            cmd = [
                ffprobe_path,
                # "error" rather than "quiet" so the warning below can report why the
                # probe failed; the JSON stays on stdout, diagnostics go to stderr.
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_streams",
                "-select_streams",
                "v:0",
                input_url,
            ]

            # URL is validated via _validate_url_safety() before this call
            result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)  # noqa: S603
            import json

            streams_data = json.loads(result.stdout)

            if streams_data.get("streams") and len(streams_data["streams"]) > 0:
                video_stream = streams_data["streams"][0]

                # Get frame rate
                fps_str = video_stream.get("r_frame_rate", "30/1")
                if "/" in fps_str:
                    num, den = map(int, fps_str.split("/"))
                    frame_rate = num / den
                else:
                    frame_rate = float(fps_str)

                # Get resolution as displayed. ffmpeg auto-rotates on decode, so a clip stored
                # landscape with a 90/270 degree rotation tag reaches filters as portrait.
                width = int(video_stream.get("width", self.DEFAULT_WIDTH))
                height = int(video_stream.get("height", self.DEFAULT_HEIGHT))
                if self._stream_rotation(video_stream) % 180 == 90:  # noqa: PLR2004
                    width, height = height, width

                # Get duration
                duration_str = video_stream.get("duration", "0")
                duration = float(duration_str) if duration_str != "N/A" else self.DEFAULT_DURATION

                return frame_rate, (width, height), duration
            return self.DEFAULT_FRAME_RATE, (self.DEFAULT_WIDTH, self.DEFAULT_HEIGHT), self.DEFAULT_DURATION  # noqa: TRY300

        except Exception as e:
            self.append_value_to_parameter(
                "logs",
                f"Warning: Could not detect video properties for {input_url!r}, using defaults: {describe_ffmpeg_failure(e)}\n",
            )
            return self.DEFAULT_FRAME_RATE, (self.DEFAULT_WIDTH, self.DEFAULT_HEIGHT), self.DEFAULT_DURATION

    @staticmethod
    def _stream_rotation(video_stream: dict[str, Any]) -> int:
        """Return the stream's display rotation in degrees, normalized to 0-359."""
        for side_data in video_stream.get("side_data_list") or []:
            if "rotation" in side_data:
                try:
                    return round(float(side_data["rotation"])) % 360
                except (TypeError, ValueError):
                    return 0
        try:
            return round(float((video_stream.get("tags") or {}).get("rotate", 0))) % 360
        except (TypeError, ValueError):
            return 0

    def _detect_audio_stream(self, input_url: str, ffprobe_path: str) -> bool:
        """Detect if the video has an audio stream."""
        try:
            cmd = [
                ffprobe_path,
                # "error" rather than "quiet" so a failed probe can say why; the stream
                # listing stays on stdout, diagnostics go to stderr.
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                input_url,
            ]

            result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)  # noqa: S603
            # If there are audio streams, ffprobe will return "audio" for each stream
            return "audio" in result.stdout.strip()
        except subprocess.CalledProcessError as e:
            # If ffprobe fails, assume no audio — but say so, since a probe failure and a
            # genuinely silent video are indistinguishable in the result.
            self.append_value_to_parameter(
                "logs",
                f"Warning: Could not detect audio streams in {input_url!r}, assuming none: {describe_ffmpeg_failure(e)}\n",
            )
            return False
        except Exception:
            # If any other error, assume no audio
            return False

    def _convert_video_input(self, value: Any) -> Any:
        """Convert video input (dict or VideoUrlArtifact) to VideoUrlArtifact.

        Note: String paths are automatically normalized to VideoUrlArtifact
        by ParameterVideo's normalize_video_input converter (runs before this).
        """
        if isinstance(value, dict):
            return dict_to_video_url_artifact(value)
        return value

    def _validate_video_input(self) -> list[Exception] | None:
        """Common video input validation."""
        exceptions = []

        # Validate that we have a video
        video = self.parameter_values.get("video")
        if not video:
            msg = "A video is required. Connect one to 'Video or Path to Video'."
            exceptions.append(ValueError(msg))
        # Make sure it's a video artifact (converter should have handled dict conversion)
        elif not isinstance(video, VideoUrlArtifact):
            msg = f"'Video or Path to Video' must be a video, got {type(video).__name__}."
            exceptions.append(ValueError(msg))
        # Make sure it has a value
        elif not video.value:
            msg = "'Video or Path to Video' has no video. Connect a video or choose a file."
            exceptions.append(ValueError(msg))

        return exceptions if exceptions else None

    def _validate_url_safety(self, url: str) -> None:
        """Validate that the URL is safe for ffmpeg processing."""
        if not validate_url(url):
            msg = f"The video URL is invalid or unsafe: {url}"
            raise ValueError(msg)

    def _get_video_input_data(self) -> tuple[str, str]:
        """Get video input URL and detected format."""
        video = self.parameter_values.get("video")
        video_artifact = to_video_artifact(video)
        input_url = File(video_artifact.value).resolve()

        detected_format = detect_video_format(video)
        if not detected_format:
            detected_format = "mp4"  # default fallback

        return input_url, detected_format

    def _create_temp_output_file(self, format_extension: str) -> tuple[str, Path]:
        """Create a temporary output file and return path."""
        with tempfile.NamedTemporaryFile(suffix=f".{format_extension}", delete=False) as output_file:
            output_path = Path(output_file.name)
        return str(output_path), output_path

    def _save_video_artifact(self, video_bytes: bytes, format_extension: str, suffix: str = "") -> VideoUrlArtifact:
        """Save video bytes and return VideoUrlArtifact."""
        dest = self._output_file.build_file()
        saved = dest.write_bytes(video_bytes)
        return VideoUrlArtifact(saved.location)

    def _run_ffmpeg_command(self, cmd: list[str], timeout: int = 300) -> None:
        """Run FFmpeg command with common error handling."""
        self.append_value_to_parameter("logs", f"Running ffmpeg command: {' '.join(cmd)}\n")

        try:
            result = subprocess.run(  # noqa: S603
                cmd, capture_output=True, text=True, check=True, timeout=timeout
            )
            self.append_value_to_parameter("logs", f"FFmpeg stdout: {result.stdout}\n")
        except subprocess.TimeoutExpired as e:
            error_msg = f"FFmpeg process timed out after {timeout} seconds"
            self.append_value_to_parameter("logs", f"ERROR: {error_msg}\n")
            raise ValueError(error_msg) from e
        except subprocess.CalledProcessError as e:
            error_msg = f"FFmpeg error: {e.stderr}"
            self.append_value_to_parameter("logs", f"ERROR: {error_msg}\n")
            raise ValueError(error_msg) from e

    def _cleanup_temp_file(self, file_path: Path) -> None:
        """Clean up temporary file with error handling."""
        try:
            file_path.unlink(missing_ok=True)
        except Exception as e:
            self.append_value_to_parameter("logs", f"Warning: Failed to clean up temporary file: {e}\n")

    def _log_video_properties(self, frame_rate: float, resolution: tuple[int, int], duration: float) -> None:
        """Log detected video properties."""
        self.append_value_to_parameter(
            "logs", f"Detected video: {resolution[0]}x{resolution[1]} @ {frame_rate}fps, duration: {duration}s\n"
        )

    def _log_format_detection(self, detected_format: str) -> None:
        """Log detected video format."""
        self.append_value_to_parameter("logs", f"Detected video format: {detected_format}\n")

    def validate_before_node_run(self) -> list[Exception] | None:
        """Common video input validation."""
        exceptions = []

        # Use base class validation for video input
        base_exceptions = self._validate_video_input()
        if base_exceptions:
            exceptions.extend(base_exceptions)

        # Add custom validation from subclasses
        custom_exceptions = self._validate_custom_parameters()
        if custom_exceptions:
            exceptions.extend(custom_exceptions)

        return exceptions if exceptions else None

    def _validate_custom_parameters(self) -> list[Exception] | None:
        """Validate custom parameters. Override in subclasses if needed."""
        return None

    def _process_video(self, input_url: str, output_path: str, **kwargs) -> None:
        """Process video using the custom FFmpeg command from subclasses."""
        try:
            # Validate URL before using in subprocess
            self._validate_url_safety(input_url)

            # Gate the read against the codec-permission policy before spawning ffmpeg.
            # A denial or failed permission check raises here so we never build or run
            # the ffmpeg command without a positive result from the engine.
            self._check_read_codec_permission(input_url)

            # Get FFmpeg paths
            _ffmpeg_path, ffprobe_path = self._get_ffmpeg_paths()

            # Detect input video properties for frame rate handling
            input_frame_rate, _, _ = self._detect_video_properties(input_url, ffprobe_path)

            # Build the FFmpeg command using the subclass implementation
            cmd = self._build_ffmpeg_command(input_url, output_path, input_frame_rate=input_frame_rate, **kwargs)

            # Use base class method to run FFmpeg command
            self._run_ffmpeg_command(cmd, timeout=300)

        except Exception as e:
            self.append_value_to_parameter("logs", f"ERROR: Error during video processing: {e!s}\n")
            raise

    def _check_read_codec_permission(self, input_url: str) -> None:
        """Ask the engine whether reading this input is permitted.

        Sends a ``CheckArtifactReadPermissionRequest`` so the decision is
        made by whichever provider owns the file's format (video, audio, etc.)
        without the node needing to know which provider that is. Raises
        ``ValueError`` unless the engine returns a recognized successful result
        with no denial, so the surrounding exception handler on ``_process_video``
        funnels the message through the node's standard error reporting.
        """
        result = GriptapeNodes.handle_request(CheckArtifactReadPermissionRequest(source_path=input_url))
        file_name = Path(input_url).name
        if not isinstance(result, CheckArtifactReadPermissionResultSuccess):
            msg = f"Cannot load '{file_name}': the video codec permission check failed. {result.result_details}"
            raise ValueError(msg)
        if result.denial is not None:
            msg = f"Cannot load '{file_name}': {result.denial.reason()}"
            raise ValueError(msg)

    def _process(self, input_url: str, detected_format: str, **kwargs) -> None:
        """Common processing wrapper."""
        # Create temporary output file using base class method
        output_path, output_path_obj = self._create_temp_output_file(detected_format)

        try:
            self.append_value_to_parameter("logs", f"{self._get_processing_description()}\n")

            # Process video using the custom implementation
            self._process_video(input_url, output_path, **kwargs)

            # Read processed video
            with output_path_obj.open("rb") as f:
                output_bytes = f.read()

            # Get output suffix from subclass
            suffix = self._get_output_suffix(**kwargs)

            # Use base class method to save video artifact
            output_artifact = self._save_video_artifact(output_bytes, detected_format, suffix)

            self.append_value_to_parameter(
                "logs", f"Successfully processed video with suffix: {suffix}.{detected_format}\n"
            )

            # Save to parameter
            self.parameter_output_values["output"] = output_artifact
        except Exception as e:
            self.append_value_to_parameter("logs", f"ERROR: Error processing video: {e!s}\n")
            raise
        finally:
            # Clean up temporary file using base class method
            self._cleanup_temp_file(output_path_obj)

    def _get_output_suffix(self, **kwargs) -> str:  # noqa: ARG002
        """Get the output filename suffix. Override in subclasses if needed."""
        return ""

    def process(self) -> AsyncResult[None]:
        """Common async processing entry point."""
        # Clear execution status at start
        self._clear_execution_status()

        # Get video input data
        input_url, detected_format = self._get_video_input_data()
        self._log_format_detection(detected_format)

        # Get custom parameters from subclasses
        custom_params = self._get_custom_parameters()

        # Initialize logs
        self.append_value_to_parameter("logs", f"[Processing {self._get_processing_description()}..]\n")

        try:
            # Run the video processing asynchronously
            self.append_value_to_parameter("logs", "[Started video processing..]\n")
            yield lambda: self._process(input_url, detected_format, **custom_params)
            self.append_value_to_parameter("logs", "[Finished video processing.]\n")

            # Report success
            result_details = f"Successfully processed video: {self._get_processing_description()}"
            self._set_status_results(was_successful=True, result_details=result_details)

        except Exception as e:
            error_message = str(e)
            self.append_value_to_parameter("logs", f"ERROR: Error processing video: {error_message}\n")

            # Report failure
            failure_details = f"Video processing failed: {error_message}"
            self._set_status_results(was_successful=False, result_details=failure_details)

            # Handle failure exception (raises if no failure output connected)
            self._handle_failure_exception(e)

    def _get_custom_parameters(self) -> dict[str, Any]:
        """Get custom parameters for processing. Override in subclasses if needed."""
        return {}

    def _generate_filename(self, suffix: str = "", extension: str = "mp4") -> str:
        """Generate a meaningful filename based on workflow and node information."""
        return generate_filename(
            node_name=self.name,
            suffix=suffix,
            extension=extension,
        )
