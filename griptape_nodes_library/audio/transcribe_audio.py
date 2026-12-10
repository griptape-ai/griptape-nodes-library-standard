from __future__ import annotations

import asyncio
import base64
import logging
import tempfile
import textwrap
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

from griptape.artifacts.audio_url_artifact import AudioUrlArtifact
from griptape_nodes.exe_types.core_types import NodeError, Parameter, ParameterGroup, ParameterMode
from griptape_nodes.exe_types.param_components.model_access_component import ModelAccessComponent
from griptape_nodes.exe_types.param_types.parameter_audio import ParameterAudio
from griptape_nodes.exe_types.param_types.parameter_dict import ParameterDict
from griptape_nodes.exe_types.param_types.parameter_float import ParameterFloat
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.files.file import File, FileLoadError
from griptape_nodes.traits.options import Options
from griptape_nodes.traits.slider import Slider

from griptape_nodes_library.llm.agent_node_support import default_cloud_model_config
from griptape_nodes_library.llm.agent_state import AgentState, messages_from_runs
from griptape_nodes_library.media import validate_url
from griptape_nodes_library.proxy import GriptapeProxyNode
from griptape_nodes_library.utils.ffmpeg_utils import get_ffmpeg_path, run_ffmpeg_cmd
from griptape_nodes_library.utils.video_utils import is_video_url_artifact

logger = logging.getLogger(__name__)

__all__ = ["TranscribeAudio"]

MODEL_CHOICES = ["whisper-1"]
DEFAULT_MODEL = MODEL_CHOICES[0]

# Migrates values saved before the dropdown stored the provider's own model id.
LEGACY_MODEL_VALUES: dict[str, str] = {
    "Whisper 1": "whisper-1",
    "gtc_whisper_1": "whisper-1",
    "gpt-4o-mini-transcribe": "whisper-1",
    "gpt-4o-transcribe": "whisper-1",
}

# Video containers the provider rejects. mp4 and webm are sent as-is: the provider accepts both.
VIDEO_EXTENSIONS = {".3gp", ".avi", ".flv", ".m4v", ".mkv", ".mov", ".mts", ".wmv"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

RESPONSE_FORMAT_CHOICES = ["json", "verbose_json"]
DEFAULT_RESPONSE_FORMAT = "json"


class TranscribeAudio(GriptapeProxyNode):
    """Transcribe audio through the Griptape Cloud model proxy."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.category = "audio"
        self.description = "Transcribe audio to text using OpenAI models via Griptape Cloud proxy"

        # --- INPUT PARAMETERS ---
        self.add_parameter(
            Parameter(
                name="agent",
                type="Agent",
                output_type="Agent",
                tooltip="Optional agent to pass through the pipeline. The transcribed text is added to the agent's conversation memory.",
                default_value=None,
                allowed_modes={ParameterMode.INPUT, ParameterMode.OUTPUT},
            )
        )

        self.add_parameter(
            ParameterAudio(
                name="audio",
                default_value=None,
                tooltip=(
                    "Audio or video to transcribe. Supported audio formats: mp3, mp4, mpeg, mpga, m4a, wav, "
                    "webm, flac. Max 25MB. A video is transcribed from its audio track."
                ),
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                ui_options={"clickable_file_browser": True, "expander": True},
            )
        )

        model_param = ParameterString(
            name="model",
            default_value=DEFAULT_MODEL,
            tooltip="Transcription model to use",
            allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
            ui_options={"display_name": "audio transcription model"},
        )
        self.add_parameter(model_param)
        # License-policy dropdown: the component adds Options + refresh Button traits,
        # marks the models the license denies, and relocates the stored value to a
        # permitted alternative if DEFAULT_MODEL is denied. The proxy base class
        # refuses to submit a denied selection.
        self._model_access = ModelAccessComponent(
            node=self,
            parameter=model_param,
            model_choices=MODEL_CHOICES,
            default_model=DEFAULT_MODEL,
            deprecated_values=LEGACY_MODEL_VALUES,
        )

        self.add_parameter(
            ParameterString(
                name="language",
                default_value=None,
                tooltip="ISO-639-1 language code (e.g. en, es, fr). Providing this improves accuracy and speed.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                placeholder_text="Auto-detect",
                ui_options={"display_name": "Language"},
            )
        )

        self.add_parameter(
            ParameterString(
                name="prompt",
                default_value=None,
                tooltip="Optional text to guide transcription style or provide context. Should match the audio language.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                multiline=True,
                placeholder_text="Optional context for the transcription...",
                ui_options={"display_name": "Prompt"},
            )
        )

        # Advanced parameters
        with ParameterGroup(name="Advanced", ui_options={"collapsed": True}) as advanced_group:
            ParameterString(
                name="response_format",
                default_value=DEFAULT_RESPONSE_FORMAT,
                tooltip="Output format. Use verbose_json for word/segment timestamps.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Options(choices=RESPONSE_FORMAT_CHOICES)},
                ui_options={"display_name": "Response Format"},
            )

            ParameterFloat(
                name="temperature",
                default_value=0.0,
                tooltip="Sampling temperature between 0 and 1. Higher values produce more random output.",
                allowed_modes={ParameterMode.INPUT, ParameterMode.PROPERTY},
                traits={Slider(min_val=0.0, max_val=1.0)},
                ui_options={"display_name": "Temperature"},
            )
        self.add_node_element(advanced_group)

        # --- OUTPUT PARAMETERS ---
        self.add_parameter(
            ParameterDict(
                name="provider_response",
                tooltip="Verbatim response from Griptape model proxy",
                allowed_modes={ParameterMode.OUTPUT},
                hide_property=True,
                hide=True,
            )
        )

        self.add_parameter(
            ParameterString(
                name="output",
                tooltip="Transcribed text from the audio",
                default_value=None,
                allowed_modes={ParameterMode.OUTPUT, ParameterMode.PROPERTY},
                settable=False,
                multiline=True,
                placeholder_text="The transcribed text",
                ui_options={"display_name": "output", "pulse_on_run": True},
            )
        )

        self.add_parameter(
            ParameterDict(
                name="words",
                tooltip="Word-level timing data (only with verbose_json response format)",
                default_value=None,
                allowed_modes={ParameterMode.OUTPUT},
                hide_property=True,
                hide=True,
            )
        )

        self.add_parameter(
            ParameterDict(
                name="segments",
                tooltip="Segment-level data with timing (only with verbose_json response format)",
                default_value=None,
                allowed_modes={ParameterMode.OUTPUT},
                hide_property=True,
                hide=True,
            )
        )

        self.add_parameter(
            ParameterString(
                name="detected_language",
                tooltip="Detected language of the audio",
                default_value=None,
                allowed_modes={ParameterMode.OUTPUT},
                hide_property=True,
                hide=True,
            )
        )

        self.add_parameter(
            ParameterFloat(
                name="duration",
                tooltip="Duration of the audio in seconds",
                default_value=None,
                allowed_modes={ParameterMode.OUTPUT},
                hide_property=True,
                hide=True,
            )
        )

        # Status parameters MUST be last; this also injects generation_id, generation_status,
        # and the Refresh affordance into the Status group.
        self._create_status_parameters(
            result_details_tooltip="Details about the transcription result or any errors",
            result_details_placeholder="Transcription status will appear here...",
            parameter_group_initially_collapsed=True,
        )

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        if parameter.name == "response_format":
            if value == "verbose_json":
                self.show_parameter_by_name("segments")
                self.show_parameter_by_name("detected_language")
                self.show_parameter_by_name("duration")
            else:
                self.hide_parameter_by_name("segments")
                self.hide_parameter_by_name("detected_language")
                self.hide_parameter_by_name("duration")
        return super().after_value_set(parameter, value)

    async def _resolve_audio_data_uri(self, audio_value: Any) -> str | None:
        """Resolve an audio parameter value to a base64 data URI.

        Args:
            audio_value: The value from the audio parameter (AudioUrlArtifact, VideoUrlArtifact, dict, or string)

        Returns:
            str | None: The base64 data URI, or None if resolution failed
        """
        if audio_value is None:
            return None

        video_url = self._video_url(audio_value)
        if video_url:
            return await self._extract_audio_data_uri(video_url)

        # Handle AudioUrlArtifact
        if isinstance(audio_value, AudioUrlArtifact):
            audio_url = audio_value.value
        elif isinstance(audio_value, dict):
            audio_url = audio_value.get("value") or audio_value.get("url", "")
        elif isinstance(audio_value, str):
            audio_url = audio_value
        else:
            return None

        if not audio_url:
            return None

        # The parameter's converter wraps a path to a video file as audio.
        if PurePosixPath(urlparse(audio_url).path).suffix.lower() in VIDEO_EXTENSIONS:
            return await self._extract_audio_data_uri(audio_url)

        try:
            # ``File`` resolves project macro paths (e.g. ``{outputs}/clip.mp3``) emitted by
            # upstream nodes, which a plain HTTP GET against the value would not.
            return await File(audio_url).aread_data_uri(fallback_mime="audio/mpeg")
        except FileLoadError as e:
            self._log(f"Failed to load audio: {e}")
            return None

    @staticmethod
    def _video_url(value: Any) -> str | None:
        """Return the location of a video input, or None when the value is not a video."""
        if is_video_url_artifact(value):
            return value.value
        if isinstance(value, dict) and value.get("type") == "VideoUrlArtifact":
            return value.get("value")
        return None

    async def _extract_audio_data_uri(self, video_url: str) -> str:
        """Extract a video's first audio track as a base64 mp3 data URI.

        The track is downmixed to 16 kHz mono speech quality, which fits about 1h45m under the
        provider's 25MB limit.

        Raises:
            NodeError: If the video can't be loaded, has no audio track, or the audio is too long.
        """
        try:
            input_path = File(video_url).resolve()
        except FileLoadError as e:
            msg = f"Could not load the video connected to 'Audio'. Check that the file still exists. {e}"
            raise NodeError(msg) from e

        if not validate_url(input_path):
            msg = f"The video connected to 'Audio' is not a valid file path or URL: {input_path}"
            raise NodeError(msg)

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as temp_file:
            output_path = Path(temp_file.name)

        try:
            cmd = [
                get_ffmpeg_path(),
                "-hide_banner",
                "-v",
                "error",
                "-i",
                input_path,
                "-map",
                "0:a:0",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-acodec",
                "libmp3lame",
                "-b:a",
                "32k",
                "-y",
                str(output_path),
            ]
            try:
                await asyncio.to_thread(run_ffmpeg_cmd, cmd, log=self._log)
            except ValueError as e:
                detail = str(e)
                # With -v error, ffmpeg's last line is the reason, e.g. "Error opening input files: No such file".
                last_line = detail.strip().splitlines()[-1] if detail.strip() else detail
                # The full stderr is in ffmpeg_error; keep the message to one short line.
                reason = textwrap.shorten(last_line.removeprefix("FFmpeg error: "), width=150, placeholder="...")
                if "matches no streams" in detail:
                    msg = "The video connected to 'Audio' has no audio track. Connect a video with sound."
                elif "timed out" in detail:
                    msg = (
                        "Extracting the audio from the video connected to 'Audio' took too long. "
                        "Use a shorter video, or a local file instead of a remote URL, and run the node again."
                    )
                else:
                    msg = (
                        f"Could not read the video connected to 'Audio' ({reason}). "
                        "Check that the file exists and plays, or reconnect the video, then run the node again."
                    )
                raise NodeError(msg, fields={"ffmpeg_error": str(e)}) from e
            audio_bytes = output_path.read_bytes()
        finally:
            output_path.unlink(missing_ok=True)

        if len(audio_bytes) > MAX_UPLOAD_BYTES:
            msg = "The audio in the video connected to 'Audio' is too long to transcribe in one request. Trim the video and run the node again."
            raise NodeError(msg)

        return f"data:audio/mpeg;base64,{base64.b64encode(audio_bytes).decode()}"

    async def _build_payload(self) -> dict[str, Any]:
        """Build the request payload for OpenAI audio transcription."""
        audio_value = self.get_parameter_value("audio")
        if audio_value is None:
            msg = "No audio provided. Please connect an audio source."
            raise ValueError(msg)

        audio_data_uri = await self._resolve_audio_data_uri(audio_value)
        if not audio_data_uri:
            msg = "Failed to load audio file. Please check the audio input."
            raise ValueError(msg)

        language = self.get_parameter_value("language")
        prompt = self.get_parameter_value("prompt")
        response_format = self.get_parameter_value("response_format") or DEFAULT_RESPONSE_FORMAT
        temperature = self.get_parameter_value("temperature")

        payload: dict[str, Any] = {
            "file": audio_data_uri,
            "response_format": response_format,
        }

        if language:
            payload["language"] = language

        if prompt:
            payload["prompt"] = prompt

        if temperature is not None and temperature != 0.0:
            payload["temperature"] = temperature

        self._log("Built transcription payload")
        return payload

    async def _parse_result(self, result_json: dict[str, Any], generation_id: str) -> None:  # noqa: ARG002
        """Parse the OpenAI transcription result and set output parameters."""
        text = result_json.get("text")
        if text is None:
            self._set_safe_defaults()
            self._set_status_results(
                was_successful=False,
                result_details="Transcription completed but no text was found in the response.",
            )
            return

        self.parameter_output_values["output"] = text

        # The proxy handles transcription so no agent run happens; append the transcript to
        # the agent's history as a completed run.
        try:
            state = AgentState.from_wire(self.get_parameter_value("agent"))
            if state.model is None:
                state.model = default_cloud_model_config()
            transcript_run = {
                "input": "I'm passing you some audio to transcribe.",
                "output": (
                    f"<Thought>I temporarily used an Audio Transcription tool</Thought>{text}"
                    '\n<THOUGHT>\nmeta={"used_tool": true, "tool": "AudioTranscriptionTool"}\n</THOUGHT>'
                ),
            }
            state.messages = [*state.messages, *messages_from_runs([transcript_run])]
            self.parameter_output_values["agent"] = state.to_wire()
        except Exception as e:
            logger.warning("TranscribeAudio: failed to thread agent: %s", e)

        # Verbose JSON fields
        words = result_json.get("words")
        if words is not None:
            self.parameter_output_values["words"] = words

        segments = result_json.get("segments")
        if segments is not None:
            self.parameter_output_values["segments"] = segments

        detected_language = result_json.get("language")
        if detected_language is not None:
            self.parameter_output_values["detected_language"] = detected_language

        duration = result_json.get("duration")
        if duration is not None:
            self.parameter_output_values["duration"] = duration

        self._set_status_results(was_successful=True, result_details="Transcription completed successfully.")

    def _set_safe_defaults(self) -> None:
        """Set safe default values for outputs."""
        self.parameter_output_values["agent"] = None
        self.parameter_output_values["output"] = None
        self.parameter_output_values["words"] = None
        self.parameter_output_values["segments"] = None
        self.parameter_output_values["detected_language"] = None
        self.parameter_output_values["duration"] = None
