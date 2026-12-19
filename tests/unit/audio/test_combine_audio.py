"""Combine Audio must encode the selected format, not only name the file after it."""

import json
import subprocess
from pathlib import Path

import pytest
from griptape.artifacts.audio_url_artifact import AudioUrlArtifact
from griptape_nodes.files.file import File
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes

from griptape_nodes_library.audio.combine_audio import CombineAudio
from griptape_nodes_library.utils.ffmpeg_utils import get_ffmpeg_paths


@pytest.mark.usefixtures("open_workflow")
@pytest.mark.parametrize(
    ("fmt", "codec", "quality"),
    [
        ("mp3", "mp3", "high"),
        ("wav", "pcm_s16le", "high"),
        ("flac", "flac", "high"),
        ("aac", "aac", "high"),
        ("ogg", "vorbis", "high"),
        ("wav", "pcm_s16le", "lossless"),
        ("flac", "flac", "lossless"),
    ],
)
def test_mix_saves_the_requested_container_and_codec(tmp_path: Path, fmt: str, codec: str, quality: str) -> None:
    ffmpeg, ffprobe = get_ffmpeg_paths()
    GriptapeNodes.ConfigManager().workspace_path = tmp_path
    # Mono at the default high quality also catches unsupported fixed Vorbis bitrates.
    tone = tmp_path / "tone.wav"
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "sine=duration=0.25", str(tone)], check=True)
    node = CombineAudio(name="test_combine_audio")
    node.set_parameter_value("track1_audio", AudioUrlArtifact(value=str(tone)))
    node.set_parameter_value("output_format", fmt)
    node.set_parameter_value("quality", quality)
    node.process()

    saved = Path(File(node.parameter_output_values["mixed_audio"].value).resolve())
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_name:format=format_name", "-of", "json", str(saved)],
        check=True,
        capture_output=True,
    )
    info = json.loads(result.stdout)
    assert info["format"]["format_name"] == fmt
    assert info["streams"][0]["codec_name"] == codec
    assert saved.suffix == f".{fmt}"
    if fmt in {"wav", "flac"}:
        # A single unmodified track should survive a lossless round trip sample-for-sample.
        def pcm(path: Path) -> bytes:
            return subprocess.check_output([ffmpeg, "-v", "error", "-i", str(path), "-f", "s16le", "-"])

        assert pcm(saved) == pcm(tone)


def test_switching_formats_keeps_custom_output_name() -> None:
    node = CombineAudio(name="test_combine_audio")
    node.set_parameter_value("output_file", "mix.v2.mp3")
    node.set_parameter_value("output_format", "flac")
    assert node.get_parameter_value("output_file") == "mix.v2.flac"


@pytest.mark.parametrize("fmt", ["mp3", "aac", "ogg"])
def test_legacy_lossless_setting_never_silently_produces_lossy_audio(fmt: str) -> None:
    node = CombineAudio(name="test_combine_audio")
    node.set_parameter_value("output_format", fmt)
    node.set_parameter_value("quality", "lossless")

    with pytest.raises(ValueError, match="WAV or FLAC"):
        node._add_codec_settings([])
