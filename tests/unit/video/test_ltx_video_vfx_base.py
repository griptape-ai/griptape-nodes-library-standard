"""Shared LTX VFX base: ffprobe parsing, the ffprobe call, image URI resolution, cleanup and errors."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import types
from typing import Any
from unittest import mock

import pytest
from griptape import artifacts
from griptape_nodes.exe_types import core_types
from PIL import Image

from griptape_nodes_library.proxy import griptape_proxy_node
from griptape_nodes_library.utils import ffmpeg_utils
from griptape_nodes_library.video import ltx_video_compositing, ltx_video_shot_edit, ltx_video_vfx_base

VIDEO_URL = "https://example.com/in.mp4"
PUBLIC_IMAGE = "https://cdn.example.com/still.png"
# Any node built on the base serves for these tests.


def _node() -> ltx_video_compositing.LTXVideoCompositing:
    return ltx_video_compositing.LTXVideoCompositing(name="Base")


# Fields the library's metadata reader requires of every stream, which a real ffprobe always writes.
STREAM_DEFAULTS: dict[str, Any] = {
    "codec_type": "video",
    "codec_name": "",
    "r_frame_rate": "0/0",
    "avg_frame_rate": "0/0",
    "time_base": "1/1000",
}


def _with_defaults(data: dict[str, Any]) -> dict[str, Any]:
    return {**data, "streams": [{**STREAM_DEFAULTS, **stream} for stream in data.get("streams", [])]}


def parse_probe_output(data: dict[str, Any]) -> ltx_video_vfx_base.VideoProbe | None:
    """Turn ffprobe JSON into a `VideoProbe` the way a real probe does: through the library's metadata reader."""
    try:
        metadata = ffmpeg_utils.parse_video_metadata(_with_defaults(data))
    except (ValueError, ZeroDivisionError):
        return None
    return ltx_video_vfx_base.video_probe_from_metadata(metadata)


def _rates(stream: dict[str, Any]) -> tuple[float, float]:
    """The (average, real) frame rates of an ffprobe stream, 0.0 where absent."""
    average = ffmpeg_utils.parse_fraction_string(stream.get("avg_frame_rate", ""))
    real = ffmpeg_utils.parse_fraction_string(stream.get("r_frame_rate", ""))
    return max(average, 0.0), max(real, 0.0)


def parse_frame_rate(stream: dict[str, Any]) -> float:
    return ltx_video_vfx_base.nominal_frame_rate(*_rates(stream))


def is_variable_frame_rate(stream: dict[str, Any]) -> bool:
    return ltx_video_vfx_base.is_variable_frame_rate(*_rates(stream))


def _ffprobe_json(stream: dict[str, Any], *, duration: str | None = None) -> str:
    data: dict[str, Any] = {"streams": [stream]}
    if duration is not None:
        data["format"] = {"duration": duration}
    return json.dumps(_with_defaults(data))


# --- probe parsing ----------------------------------------------------------------------------


def test_parse_uses_nb_frames_and_reports_frame_rate() -> None:
    data = {
        "streams": [
            {"width": 1920, "height": 1080, "duration": "4.0", "nb_frames": "96", "avg_frame_rate": "24/1"},
        ]
    }

    assert parse_probe_output(data) == ltx_video_vfx_base.VideoProbe(
        1920, 1080, 96, 4.0, 24.0, display_width=1920, display_height=1080, average_frame_rate=24.0
    )


def test_parse_falls_back_to_duration_times_frame_rate_for_frames() -> None:
    data = {"streams": [{"width": 1280, "height": 720, "duration": "10.0", "avg_frame_rate": "30000/1001"}]}

    probed = parse_probe_output(data)

    assert probed is not None
    assert probed.frames == 300
    assert probed.duration_seconds == 10.0


def test_parse_takes_duration_from_the_container_when_the_stream_has_none() -> None:
    data = {
        "streams": [{"width": 1280, "height": 720, "nb_frames": "240", "avg_frame_rate": "24/1"}],
        "format": {"duration": "10.0"},
    }

    probed = parse_probe_output(data)

    assert probed is not None
    assert probed.duration_seconds == 10.0


def test_parse_derives_duration_from_frames_and_rate() -> None:
    data = {"streams": [{"width": 1280, "height": 720, "nb_frames": "240", "avg_frame_rate": "24/1"}]}

    probed = parse_probe_output(data)

    assert probed is not None
    assert probed.duration_seconds == 10.0


def test_parse_swaps_dimensions_of_a_quarter_turned_video() -> None:
    stream = {
        "width": 1920,
        "height": 1080,
        "nb_frames": "10",
        "avg_frame_rate": "24/1",
        "side_data_list": [{"rotation": -90}],
    }

    probed = parse_probe_output({"streams": [stream]})

    assert probed is not None
    assert (probed.width, probed.height) == (1080, 1920)
    assert (probed.long_side, probed.short_side) == (1920, 1080)


@pytest.mark.parametrize("data", [{}, {"streams": []}, {"streams": [{"width": 0, "height": 720}]}])
def test_parse_returns_none_without_a_usable_video_stream(data: dict[str, Any]) -> None:
    assert parse_probe_output(data) is None


@pytest.mark.parametrize(
    ("stream", "expected"),
    [
        ({"avg_frame_rate": "30000/1001"}, 30000 / 1001),
        ({"avg_frame_rate": "0/0", "r_frame_rate": "25/1"}, 25.0),
        ({"avg_frame_rate": "abc"}, 0.0),
        ({}, 0.0),
    ],
)
def test_parse_frame_rate(stream: dict[str, Any], expected: float) -> None:
    assert parse_frame_rate(stream) == pytest.approx(expected)


# --- the ffprobe call -------------------------------------------------------------------------


def _patch_ffprobe(monkeypatch: pytest.MonkeyPatch, stdout: str) -> mock.MagicMock:
    run = mock.MagicMock(return_value=mock.MagicMock(stdout=stdout))
    monkeypatch.setattr(ffmpeg_utils, "get_ffprobe_path", lambda: "ffprobe")
    monkeypatch.setattr(ltx_video_vfx_base.media, "resolve_media_location", lambda url: url)
    # Only `ffmpeg_utils` sees the fake, so the engine's own subprocess calls (a GPU probe) are untouched.
    scoped = types.SimpleNamespace(
        run=run, TimeoutExpired=subprocess.TimeoutExpired, CalledProcessError=subprocess.CalledProcessError
    )
    monkeypatch.setattr(ffmpeg_utils, "subprocess", scoped)
    return run


def test_probe_video_runs_ffprobe_and_parses_the_output(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = {"width": 1920, "height": 1080, "nb_frames": "48", "avg_frame_rate": "24/1"}
    run = _patch_ffprobe(monkeypatch, _ffprobe_json(stream, duration="2.0"))

    probed = _node()._probe_video(VIDEO_URL)

    assert probed == ltx_video_vfx_base.VideoProbe(
        1920, 1080, 48, 2.0, 24.0, display_width=1920, display_height=1080, average_frame_rate=24.0
    )
    assert VIDEO_URL in run.call_args.args[0]


def test_probe_video_returns_none_when_ffprobe_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _patch_ffprobe(monkeypatch, "")
    run.side_effect = subprocess.CalledProcessError(1, "ffprobe")

    assert _node()._probe_video(VIDEO_URL) is None


def test_probe_video_returns_none_when_ffprobe_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise() -> None:
        msg = "FFmpeg/FFprobe not found."
        raise RuntimeError(msg)

    monkeypatch.setattr(ffmpeg_utils, "get_ffprobe_path", _raise)

    assert _node()._probe_video(VIDEO_URL) is None


@pytest.mark.parametrize(
    "stdout",
    ["not json", "{}", json.dumps({"streams": [{"codec_type": "video"}]})],
)
def test_probe_video_returns_none_for_output_the_metadata_reader_rejects(
    monkeypatch: pytest.MonkeyPatch, stdout: str
) -> None:
    _patch_ffprobe(monkeypatch, stdout)

    assert _node()._probe_video(VIDEO_URL) is None


def test_probe_video_returns_none_when_ffprobe_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _patch_ffprobe(monkeypatch, "")
    run.side_effect = subprocess.TimeoutExpired("ffprobe", 30)

    assert _node()._probe_video(VIDEO_URL) is None


def test_probe_video_returns_none_when_the_stream_lacks_a_field_the_reader_needs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = {"codec_type": "video", "width": 1920, "height": 1080}
    _patch_ffprobe(monkeypatch, json.dumps({"streams": [stream]}))

    assert _node()._probe_video(VIDEO_URL) is None


def test_probe_video_resolves_a_project_macro_path_before_probing(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = {"width": 1920, "height": 1080, "nb_frames": "48", "avg_frame_rate": "24/1"}
    run = _patch_ffprobe(monkeypatch, _ffprobe_json(stream))
    monkeypatch.setattr(ltx_video_vfx_base.media, "resolve_media_location", lambda url: f"/resolved{url}")

    _node()._probe_video("{outputs}/clip.mp4")

    assert run.call_args.args[0][-1] == "/resolved{outputs}/clip.mp4"


# --- image URIs -------------------------------------------------------------------------------


def _image_uri(magic: bytes, mime: str = "image/png") -> str:
    """A data URI whose bytes start with `magic`, padded so its base64 has no partial group."""
    return f"data:{mime};base64," + base64.b64encode(magic + b"\x00" * 48).decode()


PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff\xe0"
WEBP_MAGIC = b"RIFF\x10\x00\x00\x00WEBPVP8 "
PNG_URI = _image_uri(PNG_MAGIC)


async def _resolve_image(
    node: ltx_video_vfx_base.LTXVideoVfxBase,
    image_input: Any,
    *,
    label: str,
    reference_size: tuple[int, int] | None = None,
) -> str:
    """Run the two stages Shot Edit runs on a still: prepare it (every check), then publish it (the upload)."""
    prepared = await node._prepare_image(image_input, label=label, reference_size=reference_size)
    return await node._publish_image(prepared, label=label)


@pytest.fixture
def no_image_upload(monkeypatch: pytest.MonkeyPatch) -> mock.AsyncMock:
    """Make the public-URL upload decline, so images fall back to data URIs."""
    upload = mock.AsyncMock(return_value=None)
    monkeypatch.setattr(ltx_video_compositing.LTXVideoCompositing, "_upload_image_to_public_url", upload)
    return upload


def _read_image_as(monkeypatch: pytest.MonkeyPatch, data_uri: str | None) -> mock.AsyncMock:
    prepare = mock.AsyncMock(return_value=data_uri)
    monkeypatch.setattr(ltx_video_vfx_base.media, "prepare_media_data_uri", prepare)
    return prepare


def _pretend_image_is(monkeypatch: pytest.MonkeyPatch, decoded_size: int) -> None:
    monkeypatch.setattr(ltx_video_vfx_base.public_video_url_mixin, "decoded_data_uri_size", lambda _uri: decoded_size)


@pytest.mark.asyncio
async def test_public_image_url_passes_through_without_reading_it(monkeypatch: pytest.MonkeyPatch) -> None:
    prepare = _read_image_as(monkeypatch, PNG_URI)

    uri = await _resolve_image(_node(), artifacts.ImageUrlArtifact(PUBLIC_IMAGE), label="image")

    assert uri == PUBLIC_IMAGE
    prepare.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_image_upload")
async def test_other_images_become_data_uris(monkeypatch: pytest.MonkeyPatch) -> None:
    prepare = _read_image_as(monkeypatch, PNG_URI)

    uri = await _resolve_image(_node(), "{outputs}/still.png", label="image")

    assert uri == PNG_URI
    assert prepare.call_args.kwargs["kind"] == "image"


@pytest.mark.asyncio
async def test_missing_image_names_the_input() -> None:
    with pytest.raises(core_types.NodeError, match="Connect an image to 'first frame'"):
        await _resolve_image(_node(), None, label="first frame")


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_image_upload")
async def test_unreadable_image_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _read_image_as(monkeypatch, None)

    with pytest.raises(core_types.NodeError, match="Could not read the image in 'image'"):
        await _resolve_image(_node(), "{outputs}/missing.png", label="image")


# Image formats: PNG, JPEG and WEBP only, judged by the bytes.


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_image_upload")
@pytest.mark.parametrize(
    ("magic", "mime"),
    [(PNG_MAGIC, "image/png"), (JPEG_MAGIC, "image/jpeg"), (WEBP_MAGIC, "image/webp")],
)
async def test_png_jpeg_and_webp_are_accepted(monkeypatch: pytest.MonkeyPatch, magic: bytes, mime: str) -> None:
    _read_image_as(monkeypatch, _image_uri(magic, "application/octet-stream"))

    uri = await _resolve_image(_node(), "{outputs}/still", label="image")

    # The declared MIME type is replaced by the one the bytes show.
    assert uri.startswith(f"data:{mime};base64,")


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_image_upload")
@pytest.mark.parametrize(
    "magic",
    [b"GIF89a", b"BM\x00\x00", b"II*\x00", b"RIFF\x10\x00\x00\x00WAVEfmt ", b"not an image"],
)
async def test_other_image_formats_are_rejected(monkeypatch: pytest.MonkeyPatch, magic: bytes) -> None:
    _read_image_as(monkeypatch, _image_uri(magic, "image/png"))

    with pytest.raises(core_types.NodeError, match="isn't a PNG, JPEG or WEBP file"):
        await _resolve_image(_node(), "{outputs}/still", label="image")


@pytest.mark.asyncio
async def test_a_wrong_format_is_rejected_before_any_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    upload = mock.AsyncMock(return_value="https://storage.example.com/x.gif")
    monkeypatch.setattr(ltx_video_compositing.LTXVideoCompositing, "_upload_image_to_public_url", upload)
    _read_image_as(monkeypatch, _image_uri(b"GIF89a"))

    with pytest.raises(core_types.NodeError):
        await _resolve_image(_node(), "{outputs}/anim.gif", label="image")

    upload.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("extension", [".gif", ".GIF", ".bmp", ".tiff", ".heic", ".avif", ".svg"])
async def test_public_url_with_another_image_extension_is_rejected(extension: str) -> None:
    with pytest.raises(core_types.NodeError, match="LTX accepts PNG, JPEG or WEBP"):
        await _resolve_image(_node(), f"https://cdn.example.com/still{extension}?sig=1", label="image")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "https://cdn.example.com/still.png",
        "https://cdn.example.com/still.JPG",
        "https://cdn.example.com/still.webp?x=1",
        "https://cdn.example.com/still",
        "https://cdn.example.com/render.php?id=3",
        "https://cdn.example.com/v1.2/still",
    ],
)
async def test_public_url_with_an_accepted_or_unclear_extension_passes_through(url: str) -> None:
    assert await _resolve_image(_node(), url, label="image") == url


# Image sizes: 7 MB encoded as a data URI, 15 MB by URL or upload.

DATA_URI_LIMIT = ltx_video_vfx_base.MAX_IMAGE_DATA_URI_SIZE_BYTES
FILE_LIMIT = ltx_video_vfx_base.MAX_IMAGE_FILE_SIZE_BYTES


def test_the_data_uri_limit_is_7_mb_encoded() -> None:
    assert DATA_URI_LIMIT == 7 * 1024 * 1024 * 3 // 4
    assert FILE_LIMIT == 15 * 1024 * 1024


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_image_upload")
async def test_data_uri_image_at_7_mb_encoded_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    _read_image_as(monkeypatch, PNG_URI)
    _pretend_image_is(monkeypatch, DATA_URI_LIMIT)

    assert await _resolve_image(_node(), "{outputs}/still.png", label="image") == PNG_URI


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_image_upload")
async def test_data_uri_image_over_7_mb_encoded_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _read_image_as(monkeypatch, PNG_URI)
    _pretend_image_is(monkeypatch, DATA_URI_LIMIT + 1)

    with pytest.raises(core_types.NodeError, match="up to 7 MB encoded"):
        await _resolve_image(_node(), "{outputs}/still.png", label="image")


@pytest.mark.asyncio
async def test_uploaded_image_between_7_and_15_mb_is_sent_by_url(monkeypatch: pytest.MonkeyPatch) -> None:
    upload = mock.AsyncMock(return_value="https://storage.example.com/bucket/still.png?sig=1")
    monkeypatch.setattr(ltx_video_compositing.LTXVideoCompositing, "_upload_image_to_public_url", upload)
    _read_image_as(monkeypatch, PNG_URI)
    _pretend_image_is(monkeypatch, FILE_LIMIT)

    uri = await _resolve_image(_node(), "{outputs}/still.png", label="image")

    assert uri == "https://storage.example.com/bucket/still.png?sig=1"


@pytest.mark.asyncio
async def test_image_over_15_mb_is_rejected_even_when_it_could_be_uploaded(monkeypatch: pytest.MonkeyPatch) -> None:
    upload = mock.AsyncMock(return_value="https://storage.example.com/bucket/still.png?sig=1")
    monkeypatch.setattr(ltx_video_compositing.LTXVideoCompositing, "_upload_image_to_public_url", upload)
    _read_image_as(monkeypatch, PNG_URI)
    _pretend_image_is(monkeypatch, FILE_LIMIT + 1)

    with pytest.raises(core_types.NodeError, match="over LTX's 15 MB limit for images"):
        await _resolve_image(_node(), "{outputs}/still.png", label="image")

    upload.assert_not_called()


@pytest.mark.asyncio
async def test_local_image_is_uploaded_to_a_public_url_instead_of_inlined(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    upload = mock.AsyncMock(return_value="https://storage.example.com/bucket/still.png?sig=1")
    monkeypatch.setattr(node, "_upload_image_to_public_url", upload)
    _read_image_as(monkeypatch, PNG_URI)

    uri = await _resolve_image(node, "{outputs}/still.png", label="image")

    assert uri == "https://storage.example.com/bucket/still.png?sig=1"


@pytest.mark.asyncio
async def test_the_mime_corrected_data_uri_is_what_gets_uploaded(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    upload = mock.AsyncMock(return_value="https://storage.example.com/bucket/still.png?sig=1")
    monkeypatch.setattr(node, "_upload_image_to_public_url", upload)
    # PNG bytes labelled image/jpg: the upload must carry the PNG type the bytes show.
    _read_image_as(monkeypatch, _image_uri(PNG_MAGIC, "image/jpg"))

    await _resolve_image(node, "{outputs}/still", label="image")

    assert upload.call_args.args[0] == PNG_URI


@pytest.mark.asyncio
async def test_a_public_url_is_not_uploaded(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    upload = mock.AsyncMock()
    monkeypatch.setattr(node, "_upload_image_to_public_url", upload)

    assert await _resolve_image(node, PUBLIC_IMAGE, label="image") == PUBLIC_IMAGE
    upload.assert_not_called()


@pytest.mark.asyncio
async def test_preparing_an_image_never_uploads_it(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    upload = mock.AsyncMock(return_value="https://storage.example.com/x.png")
    monkeypatch.setattr(node, "_upload_image_to_public_url", upload)
    _read_image_as(monkeypatch, PNG_URI)

    assert await node._prepare_image("{outputs}/still.png", label="image") == PNG_URI
    upload.assert_not_called()


@pytest.mark.asyncio
async def test_image_upload_failure_returns_none_so_the_caller_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    node._reset_video_uploads()

    def _fail(*_args: Any, **_kwargs: Any) -> None:
        msg = "no credentials"
        raise ValueError(msg)

    monkeypatch.setattr(ltx_video_vfx_base.public_video_url_mixin, "PublicArtifactUrlParameter", _fail)

    assert await node._upload_image_to_public_url("{outputs}/still.png") is None


@pytest.mark.asyncio
async def test_image_upload_passes_a_public_url_through_and_tracks_nothing() -> None:
    node = _node()
    node._reset_video_uploads()

    assert await node._upload_image_to_public_url(artifacts.ImageUrlArtifact(PUBLIC_IMAGE)) == PUBLIC_IMAGE
    assert node._pending_video_uploads == []


@pytest.mark.asyncio
async def test_image_upload_is_tracked_for_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    node._reset_video_uploads()
    helper = mock.MagicMock()
    helper.aget_public_url_for_parameter = mock.AsyncMock(return_value="https://storage.example.com/x.png")

    def _factory(*, node: Any, artifact_url_parameter: Any) -> mock.MagicMock:
        helper.add_input_parameters.side_effect = lambda: node.add_parameter(artifact_url_parameter)
        return helper

    monkeypatch.setattr(ltx_video_vfx_base.public_video_url_mixin, "PublicArtifactUrlParameter", _factory)

    assert await node._upload_image_to_public_url("{outputs}/still.png") == "https://storage.example.com/x.png"

    assert [pending for pending, _ in node._pending_video_uploads] == [helper]
    scratch_name = node._pending_video_uploads[0][1]
    assert scratch_name.startswith("_image_upload_")
    assert node.parameter_values[scratch_name] == "{outputs}/still.png"


# The image upload is the mixin's media upload with the image kind; both kinds share one flow.


def _fake_upload_helper(monkeypatch: pytest.MonkeyPatch) -> tuple[mock.MagicMock, list[str]]:
    """Replace `PublicArtifactUrlParameter` with a stub, returning it and the artifact types it was built for."""
    helper = mock.MagicMock()
    helper.aget_public_url_for_parameter = mock.AsyncMock(return_value="https://storage.example.com/x")
    artifact_types: list[str] = []

    def _factory(*, node: Any, artifact_url_parameter: Any) -> mock.MagicMock:
        artifact_types.append(artifact_url_parameter.type)
        helper.add_input_parameters.side_effect = lambda: node.add_parameter(artifact_url_parameter)
        return helper

    monkeypatch.setattr(ltx_video_vfx_base.public_video_url_mixin, "PublicArtifactUrlParameter", _factory)
    return helper, artifact_types


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "prefix", "artifact_type"),
    [("video", "_video_upload_", "VideoUrlArtifact"), ("image", "_image_upload_", "ImageUrlArtifact")],
)
async def test_the_media_upload_uses_the_artifact_type_and_scratch_name_of_its_kind(
    monkeypatch: pytest.MonkeyPatch, kind: str, prefix: str, artifact_type: str
) -> None:
    node = _node()
    node._reset_video_uploads()
    helper, artifact_types = _fake_upload_helper(monkeypatch)

    url = await node._upload_media_to_public_url("{outputs}/file", kind=kind)  # type: ignore[arg-type]

    assert url == "https://storage.example.com/x"
    assert artifact_types == [artifact_type]
    assert [pending for pending, _ in node._pending_video_uploads] == [helper]
    scratch_name = node._pending_video_uploads[0][1]
    assert scratch_name.startswith(prefix)
    assert node.parameter_values[scratch_name] == "{outputs}/file"


@pytest.mark.asyncio
async def test_the_video_upload_is_the_video_kind_of_the_media_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    node._reset_video_uploads()
    _, artifact_types = _fake_upload_helper(monkeypatch)

    assert await node._upload_video_to_public_url("{outputs}/clip.mp4") == "https://storage.example.com/x"
    assert artifact_types == ["VideoUrlArtifact"]
    assert node._pending_video_uploads[0][1].startswith("_video_upload_")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["video", "image"])
async def test_a_failed_media_upload_returns_none_for_either_kind(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    node = _node()
    node._reset_video_uploads()

    def _fail(*_args: Any, **_kwargs: Any) -> None:
        msg = "no credentials"
        raise ValueError(msg)

    monkeypatch.setattr(ltx_video_vfx_base.public_video_url_mixin, "PublicArtifactUrlParameter", _fail)

    assert await node._upload_media_to_public_url("{outputs}/file", kind=kind) is None  # type: ignore[arg-type]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["video", "image"])
async def test_a_public_url_passes_through_the_media_upload_for_either_kind(kind: str) -> None:
    node = _node()
    node._reset_video_uploads()
    url = "https://cdn.example.com/file"

    assert await node._upload_media_to_public_url(url, kind=kind) == url  # type: ignore[arg-type]
    assert node._pending_video_uploads == []


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["video", "image"])
async def test_nothing_to_upload_returns_none_for_either_kind(kind: str) -> None:
    node = _node()
    node._reset_video_uploads()

    assert await node._upload_media_to_public_url(None, kind=kind) is None  # type: ignore[arg-type]


# --- video format, frame rate and size -------------------------------------------------------


def _probe_data(**overrides: Any) -> ltx_video_vfx_base.VideoProbe:
    fields: dict[str, Any] = {
        "width": 1920,
        "height": 1080,
        "frames": 100,
        "duration_seconds": 4.0,
        "frame_rate": 25.0,
        "codec_name": "h264",
        "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
        "size_bytes": 10 * 1024 * 1024,
    }
    return ltx_video_vfx_base.VideoProbe(**{**fields, **overrides})


def test_parse_reports_codec_container_and_file_size() -> None:
    data = {
        "streams": [{"width": 1920, "height": 1080, "codec_name": "HEVC", "nb_frames": "48", "avg_frame_rate": "24/1"}],
        "format": {"format_name": "matroska,webm", "size": "1234567", "duration": "2.0"},
    }

    probed = parse_probe_output(data)

    assert probed is not None
    assert (probed.codec_name, probed.format_name, probed.size_bytes) == ("hevc", "matroska,webm", 1234567)


def test_parse_leaves_unreported_codec_container_and_size_unknown() -> None:
    probed = parse_probe_output({"streams": [{"width": 1920, "height": 1080, "nb_frames": "48"}]})

    assert probed is not None
    assert (probed.codec_name, probed.format_name, probed.size_bytes) == ("", "", 0)
    assert probed.variable_frame_rate is False


def test_ffprobe_is_asked_for_streams_and_format(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _patch_ffprobe(monkeypatch, _ffprobe_json({"width": 1920, "height": 1080, "nb_frames": "48"}))

    _node()._probe_video(VIDEO_URL)

    # -show_streams carries codec_name and the frame rates; -show_format carries format_name and size.
    command = run.call_args.args[0]
    assert "-show_streams" in command
    assert "-show_format" in command


@pytest.mark.parametrize("codec", ["h264", "hevc", "", "H264"])
def test_h264_h265_and_unknown_codecs_are_accepted(codec: str) -> None:
    _node()._check_video_format(_probe_data(codec_name=codec.lower()))


@pytest.mark.parametrize("codec", ["prores", "vp9", "av1", "mpeg4", "vp8", "mjpeg"])
def test_other_codecs_are_rejected_with_a_conversion_hint(codec: str) -> None:
    with pytest.raises(core_types.NodeError, match=rf"'{codec}' codec.*Convert it to H.264 MP4"):
        _node()._check_video_format(_probe_data(codec_name=codec))


@pytest.mark.parametrize(
    "format_name",
    ["mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm", "matroska", "mp4", "mov", ""],
)
def test_mp4_mov_mkv_and_unknown_containers_are_accepted(format_name: str) -> None:
    _node()._check_video_format(_probe_data(format_name=format_name))


@pytest.mark.parametrize("format_name", ["avi", "webm", "flv", "mpegts", "ogg"])
def test_other_containers_are_rejected_with_a_conversion_hint(format_name: str) -> None:
    with pytest.raises(core_types.NodeError, match=rf"'{format_name}' container.*Convert it to H.264 MP4"):
        _node()._check_video_format(_probe_data(format_name=format_name))


@pytest.mark.parametrize(
    ("stream", "variable"),
    [
        ({"avg_frame_rate": "25/1", "r_frame_rate": "25/1"}, False),
        # NTSC rates differ by 0.1% between the two readings.
        ({"avg_frame_rate": "30000/1001", "r_frame_rate": "30/1"}, False),
        # Three dropped frames in an 8 s 30 fps clip (237/8 against 30) is a 1.25% difference.
        ({"avg_frame_rate": "237/8", "r_frame_rate": "30/1"}, False),
        # One timestamp hiccup (7200/239 against 30).
        ({"avg_frame_rate": "7200/239", "r_frame_rate": "30/1"}, False),
        # Just under and just over the 5% tolerance.
        ({"avg_frame_rate": "100/1", "r_frame_rate": "105/1"}, False),
        ({"avg_frame_rate": "100/1", "r_frame_rate": "106/1"}, True),
        ({"avg_frame_rate": "106/1", "r_frame_rate": "100/1"}, True),
        ({"avg_frame_rate": "25/1", "r_frame_rate": "75/1"}, True),
        # Field-coded interlaced (ratio 2) and soft-telecined (ratio 1.25) video is not variable.
        ({"avg_frame_rate": "25/1", "r_frame_rate": "50/1"}, False),
        ({"avg_frame_rate": "50/1", "r_frame_rate": "25/1"}, False),
        ({"avg_frame_rate": "24/1", "r_frame_rate": "30/1"}, False),
        # A ratio close to, but more than 1% from, those two is variable.
        ({"avg_frame_rate": "25/1", "r_frame_rate": "51/1"}, True),
        ({"avg_frame_rate": "24/1", "r_frame_rate": "30.5/1"}, True),
        # A missing, zero or malformed reading can't be judged.
        ({"avg_frame_rate": "25/1"}, False),
        ({"r_frame_rate": "50/1"}, False),
        ({"avg_frame_rate": "0/0", "r_frame_rate": "50/1"}, False),
        ({"avg_frame_rate": "abc", "r_frame_rate": "50/1"}, False),
        ({}, False),
    ],
)
def test_variable_frame_rate_detection(stream: dict[str, Any], *, variable: bool) -> None:
    assert is_variable_frame_rate(stream) is variable


def test_parse_marks_a_variable_frame_rate_video() -> None:
    stream = {"width": 1920, "height": 1080, "nb_frames": "48", "avg_frame_rate": "25/1", "r_frame_rate": "75/1"}

    probed = parse_probe_output({"streams": [stream]})

    assert probed is not None
    assert probed.variable_frame_rate is True


def test_a_variable_frame_rate_video_passes_the_format_check() -> None:
    _node()._check_video_format(_probe_data(variable_frame_rate=True))


def test_a_variable_frame_rate_video_is_warned_about_not_rejected() -> None:
    node = _node()
    node.status_component = mock.MagicMock()

    node._check_video_input(_probe_data(variable_frame_rate=True))

    message = node.status_component.clear_execution_status.call_args.kwargs["initial_message"]
    assert "seems to have a variable frame rate" in message
    assert "re-encode it at a constant frame rate" in message
    assert node._run_warnings == [message]


def test_a_constant_frame_rate_video_gets_no_warning() -> None:
    node = _node()
    node.status_component = mock.MagicMock()

    node._check_video_input(_probe_data())

    node.status_component.clear_execution_status.assert_not_called()
    assert node._run_warnings == []


def test_warnings_of_one_run_are_shown_together() -> None:
    node = _node()
    node.status_component = mock.MagicMock()

    node._warn("First notice.")
    node._warn("Second notice.")

    assert node.status_component.clear_execution_status.call_args.kwargs["initial_message"] == (
        "First notice.\n\nSecond notice."
    )


@pytest.mark.asyncio
async def test_a_new_run_starts_without_the_previous_runs_warnings(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    node.status_component = mock.MagicMock()
    node._warn("Old notice.")
    monkeypatch.setattr(
        ltx_video_vfx_base.proxy.GriptapeProxyNode, "_process_generation", mock.AsyncMock(return_value=None)
    )

    await node._process_generation()
    node._warn("New notice.")

    assert node._run_warnings == ["New notice."]


def test_video_size_limit_is_checked_at_the_edges() -> None:
    node = _node()
    limit = ltx_video_compositing.LTXVideoCompositing.MAX_VIDEO_BYTES

    node._check_video_size(_probe_data(size_bytes=limit))
    node._check_video_size(_probe_data(size_bytes=0))
    with pytest.raises(core_types.NodeError, match="over the 100 MB limit"):
        node._check_video_size(_probe_data(size_bytes=limit + 1))


# --- probe parsing: frame counts, durations and rates on real-world files ---------------------


def test_stream_copy_trim_counts_only_the_frames_inside_the_edit_list() -> None:
    # `-ss 7 -t 8 -c copy` leaves 362 samples, most hidden by an edit list, in an 8.08 s clip at 24 fps.
    stream = {
        "width": 1280,
        "height": 720,
        "nb_frames": "362",
        "duration": "8.083333",
        "avg_frame_rate": "24/1",
        "r_frame_rate": "24/1",
    }

    probed = parse_probe_output({"streams": [stream], "format": {"duration": "8.083333", "nb_streams": "1"}})

    assert probed is not None
    assert probed.frames == 194
    assert probed.duration_seconds == pytest.approx(8.083333)


def test_frame_count_is_kept_when_it_is_below_the_duration_estimate() -> None:
    stream = {"width": 1280, "height": 720, "nb_frames": "119", "duration": "5.0", "avg_frame_rate": "24/1"}

    probed = parse_probe_output({"streams": [stream]})

    assert probed is not None
    assert probed.frames == 119


MKV_STREAM = {
    "width": 1280,
    "height": 720,
    "avg_frame_rate": "24/1",
    "r_frame_rate": "24/1",
    "tags": {"DURATION": "00:00:10.000000000"},
}


def test_mkv_video_duration_comes_from_the_stream_tag_not_the_longer_audio() -> None:
    probed = parse_probe_output({"streams": [MKV_STREAM], "format": {"duration": "11.023", "nb_streams": "2"}})

    assert probed is not None
    assert probed.duration_seconds == 10.0
    assert probed.frames == 240


def test_clock_durations_with_hours_and_minutes_are_read() -> None:
    stream = {**MKV_STREAM, "tags": {"DURATION-eng": "01:02:03.500000000"}}

    probed = parse_probe_output({"streams": [stream]})

    assert probed is not None
    assert probed.duration_seconds == pytest.approx(3723.5)


def test_format_duration_of_a_multi_stream_file_is_not_the_videos() -> None:
    stream = {key: value for key, value in MKV_STREAM.items() if key != "tags"}

    probed = parse_probe_output({"streams": [stream], "format": {"duration": "21.023", "nb_streams": "2"}})

    assert probed is not None
    assert probed.duration_seconds == 0.0
    assert probed.frames == 0


def test_format_duration_of_a_single_stream_file_is_used() -> None:
    stream = {key: value for key, value in MKV_STREAM.items() if key != "tags"}

    probed = parse_probe_output({"streams": [stream], "format": {"duration": "5.0", "nb_streams": "1"}})

    assert probed is not None
    assert probed.duration_seconds == 5.0
    assert probed.frames == 120


@pytest.mark.parametrize("tag", ["", "N/A", "10", "aa:bb:cc"])
def test_an_unreadable_duration_tag_leaves_the_duration_unknown(tag: str) -> None:
    stream = {**MKV_STREAM, "tags": {"DURATION": tag}}

    probed = parse_probe_output({"streams": [stream], "format": {"duration": "9.0", "nb_streams": "2"}})

    assert probed is not None
    assert probed.duration_seconds == 0.0


def test_a_known_frame_count_still_gives_a_duration_without_any_duration() -> None:
    stream = {"width": 1280, "height": 720, "nb_frames": "48", "avg_frame_rate": "24/1"}

    probed = parse_probe_output({"streams": [stream], "format": {"duration": "30", "nb_streams": "2"}})

    assert probed is not None
    assert probed.duration_seconds == 2.0


@pytest.mark.parametrize(
    ("stream", "expected"),
    [
        # A timestamp hiccup moves the average to 30.125 fps; the real rate is the one to judge a range by.
        ({"avg_frame_rate": "7200/239", "r_frame_rate": "30/1"}, 30.0),
        ({"avg_frame_rate": "30000/1001", "r_frame_rate": "30000/1001"}, 30000 / 1001),
        ({"avg_frame_rate": "24/1", "r_frame_rate": "0/0"}, 24.0),
        ({"avg_frame_rate": "24/1"}, 24.0),
        ({"r_frame_rate": "25/1"}, 25.0),
    ],
)
def test_the_reported_frame_rate_is_the_real_rate_falling_back_to_the_average(
    stream: dict[str, Any], expected: float
) -> None:
    assert parse_frame_rate(stream) == pytest.approx(expected)


def test_a_timestamp_hiccup_does_not_push_a_30_fps_clip_over_the_shot_edit_limit() -> None:
    stream = {
        "width": 1280,
        "height": 720,
        "nb_frames": "240",
        "duration": "7.966667",
        "avg_frame_rate": "7200/239",
        "r_frame_rate": "30/1",
    }
    probed = parse_probe_output({"streams": [stream]})
    assert probed is not None

    shot_edit = ltx_video_shot_edit.LTXVideoShotEdit(name="Edit")
    shot_edit.status_component = mock.MagicMock()
    shot_edit._check_limits(probed)
    _node()._check_limits(probed)
    shot_edit.status_component.clear_execution_status.assert_not_called()


def test_probe_video_skips_the_probe_on_an_os_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # An enormous data URI passed as an argument raises "Argument list too long" (E2BIG).
    run = _patch_ffprobe(monkeypatch, "")
    run.side_effect = OSError(7, "Argument list too long")

    assert _node()._probe_video("data:video/mp4;base64,AAAA") is None


def test_probe_video_skips_the_probe_when_ffprobe_cannot_be_started(monkeypatch: pytest.MonkeyPatch) -> None:
    run = _patch_ffprobe(monkeypatch, "")
    run.side_effect = FileNotFoundError("ffprobe")

    assert _node()._probe_video(VIDEO_URL) is None


# --- keyframe aspect ratio --------------------------------------------------------------------


def _png_bytes(width: int, height: int, *, orientation: int | None = None) -> bytes:
    image = Image.new("RGB", (width, height), "red")
    exif = image.getexif()
    if orientation is not None:
        exif[0x0112] = orientation
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", exif=exif)
    return buffer.getvalue()


def _encoded(width: int, height: int, *, orientation: int | None = None) -> str:
    return base64.b64encode(_png_bytes(width, height, orientation=orientation)).decode()


def _check_aspect(encoded: str, reference: tuple[int, int]) -> None:
    ltx_video_compositing.LTXVideoCompositing._check_image_aspect_ratio(encoded, reference, label="keyframe image 1")


def test_an_image_with_the_videos_aspect_ratio_passes() -> None:
    _check_aspect(_encoded(1920, 1080), (1920, 1080))
    _check_aspect(_encoded(960, 540), (1920, 1080))


def test_aspect_ratio_within_1_percent_passes_and_over_fails() -> None:
    # 1920x1080 is 1.7778. 1.01 x that is 1.7956, so 1795 x 1000 (1.795) passes and 1800 x 1000 (1.8) fails.
    _check_aspect(_encoded(1795, 1000), (1920, 1080))
    with pytest.raises(
        core_types.NodeError, match=r"keyframe image 1' is 1800x1000.*within 1% of the video's aspect ratio"
    ):
        _check_aspect(_encoded(1800, 1000), (1920, 1080))


def test_a_different_aspect_ratio_is_rejected_with_both_sizes_in_the_message() -> None:
    with pytest.raises(core_types.NodeError, match=r"1080x1080.*source video is 1920x1080"):
        _check_aspect(_encoded(1080, 1080), (1920, 1080))


def test_an_exif_rotated_image_is_judged_by_its_displayed_orientation() -> None:
    # Stored 1080x1920 with orientation 6, it is displayed 1920x1080: it matches a landscape video...
    _check_aspect(_encoded(1080, 1920, orientation=6), (1920, 1080))
    # ...and the same pixels with no orientation are a portrait image and do not.
    with pytest.raises(core_types.NodeError, match="aspect ratio"):
        _check_aspect(_encoded(1080, 1920), (1920, 1080))


def test_an_exif_rotation_can_also_make_a_stored_landscape_image_portrait() -> None:
    with pytest.raises(core_types.NodeError, match="aspect ratio"):
        _check_aspect(_encoded(1920, 1080, orientation=8), (1920, 1080))
    _check_aspect(_encoded(1920, 1080, orientation=8), (1080, 1920))


@pytest.mark.parametrize("orientation", [1, 2, 3, 4])
def test_exif_orientations_without_a_quarter_turn_keep_the_stored_shape(orientation: int) -> None:
    _check_aspect(_encoded(1920, 1080, orientation=orientation), (1920, 1080))


def test_the_aspect_check_is_skipped_when_the_image_cannot_be_read() -> None:
    _check_aspect(base64.b64encode(b"\x89PNG\r\n\x1a\nnot really").decode(), (1920, 1080))


@pytest.mark.parametrize("reference", [(0, 0), (1920, 0), (0, 1080)])
def test_the_aspect_check_is_skipped_when_the_video_size_is_unknown(reference: tuple[int, int]) -> None:
    _check_aspect(_encoded(100, 100), reference)


@pytest.mark.asyncio
async def test_resolving_an_image_checks_its_aspect_ratio_before_uploading(monkeypatch: pytest.MonkeyPatch) -> None:
    upload = mock.AsyncMock(return_value="https://storage.example.com/x.png")
    monkeypatch.setattr(ltx_video_compositing.LTXVideoCompositing, "_upload_image_to_public_url", upload)
    _read_image_as(monkeypatch, "data:image/png;base64," + _encoded(1080, 1080))

    with pytest.raises(core_types.NodeError, match="aspect ratio"):
        await _resolve_image(_node(), "{outputs}/still.png", label="image", reference_size=(1920, 1080))

    upload.assert_not_called()


@pytest.mark.asyncio
async def test_resolving_an_image_without_a_reference_size_skips_the_aspect_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ltx_video_compositing.LTXVideoCompositing,
        "_upload_image_to_public_url",
        mock.AsyncMock(return_value="https://x.example/a.png"),
    )
    _read_image_as(monkeypatch, "data:image/png;base64," + _encoded(1080, 1080))

    assert await _resolve_image(_node(), "{outputs}/still.png", label="image") == "https://x.example/a.png"


@pytest.mark.asyncio
async def test_a_public_url_image_is_not_aspect_checked() -> None:
    uri = await _resolve_image(_node(), PUBLIC_IMAGE, label="image", reference_size=(1920, 1080))

    assert uri == PUBLIC_IMAGE


# --- interlaced and soft-telecined frame rates ------------------------------------------------

PAFF_STREAM = {
    "width": 1920,
    "height": 1080,
    "nb_frames": "150",
    "duration": "5.005",
    "avg_frame_rate": "30000/1001",
    "r_frame_rate": "60000/1001",
}
SOFT_TELECINE_STREAM = {
    "width": 1920,
    "height": 1080,
    "nb_frames": "120",
    "duration": "5.005",
    "avg_frame_rate": "24000/1001",
    "r_frame_rate": "30000/1001",
}


def test_interlaced_video_reports_its_frame_rate_not_its_field_rate() -> None:
    # r_frame_rate is the 59.94 field rate of 29.97i video.
    assert parse_frame_rate(PAFF_STREAM) == pytest.approx(30000 / 1001)
    assert is_variable_frame_rate(PAFF_STREAM) is False

    probed = parse_probe_output({"streams": [PAFF_STREAM]})

    assert probed is not None
    assert probed.frame_rate == pytest.approx(30000 / 1001)
    assert probed.variable_frame_rate is False
    assert probed.frames == 150


def test_soft_telecined_video_reports_its_film_rate_not_its_pulldown_rate() -> None:
    # r_frame_rate is the 29.97 pulldown rate of 23.976 fps film.
    assert parse_frame_rate(SOFT_TELECINE_STREAM) == pytest.approx(24000 / 1001)
    assert is_variable_frame_rate(SOFT_TELECINE_STREAM) is False

    probed = parse_probe_output({"streams": [SOFT_TELECINE_STREAM]})

    assert probed is not None
    assert probed.frame_rate == pytest.approx(24000 / 1001)
    assert probed.frames == 120


@pytest.mark.parametrize(
    ("average", "real", "expected"),
    [
        # Just inside and just outside 1% of the 2.0 and 1.25 ratios keep the real rate first only outside.
        ("25/1", "50/1", 25.0),
        ("25/1", "50.4/1", 25.0),
        ("25/1", "51/1", 51.0),
        ("24/1", "30/1", 24.0),
        ("24/1", "30.2/1", 24.0),
        ("24/1", "30.5/1", 30.5),
        # Equal or near-equal rates are not benign ratios: the real rate wins.
        ("7200/239", "30/1", 30.0),
        ("30/1", "30/1", 30.0),
    ],
)
def test_the_average_rate_is_used_only_for_the_two_benign_ratios(average: str, real: str, expected: float) -> None:
    stream = {"avg_frame_rate": average, "r_frame_rate": real}

    assert parse_frame_rate(stream) == pytest.approx(expected)


# --- displayed size (pixel aspect ratio) ------------------------------------------------------


def _sar_probe(stream_extra: dict[str, Any]) -> ltx_video_vfx_base.VideoProbe:
    stream = {"width": 1440, "height": 1080, "nb_frames": "48", "avg_frame_rate": "24/1", **stream_extra}
    probed = parse_probe_output({"streams": [stream]})
    assert probed is not None
    return probed


def test_an_anamorphic_video_is_shown_wider_than_it_is_coded() -> None:
    probed = _sar_probe({"sample_aspect_ratio": "4:3"})

    assert (probed.width, probed.height) == (1440, 1080)
    assert probed.displayed_size == (1920, 1080)


@pytest.mark.parametrize("sar", ["1:1", "0:1", "N/A", "0:0", "abc", "4:0", "-1:1", "", None])
def test_a_square_missing_or_unusable_pixel_aspect_ratio_leaves_the_size_alone(sar: str | None) -> None:
    extra = {} if sar is None else {"sample_aspect_ratio": sar}

    assert _sar_probe(extra).displayed_size == (1440, 1080)


def test_a_slash_separated_pixel_aspect_ratio_is_read_too() -> None:
    assert _sar_probe({"sample_aspect_ratio": "4/3"}).displayed_size == (1920, 1080)


def test_a_narrow_pixel_makes_the_picture_narrower() -> None:
    probed = _sar_probe({"width": 1920, "sample_aspect_ratio": "3:4"})

    assert probed.displayed_size == (1440, 1080)


def test_the_displayed_size_of_a_rotated_anamorphic_video_is_turned_upright() -> None:
    # Stored 1440x1080 with a 4:3 pixel and a quarter turn: shown 1080x1920, coded 1080x1440 upright.
    probed = _sar_probe({"sample_aspect_ratio": "4:3", "side_data_list": [{"rotation": -90}]})

    assert (probed.width, probed.height) == (1080, 1440)
    assert probed.displayed_size == (1080, 1920)


def test_a_rotate_tag_turns_an_anamorphic_video_the_same_way() -> None:
    probed = _sar_probe({"sample_aspect_ratio": "4:3", "tags": {"rotate": "90"}})

    assert (probed.width, probed.height) == (1080, 1440)
    assert probed.displayed_size == (1080, 1920)


def test_the_displayed_size_defaults_to_the_coded_size_when_unknown() -> None:
    assert ltx_video_vfx_base.VideoProbe(1920, 1080, 10, 1.0, 24.0).displayed_size == (1920, 1080)


# --- probing and checking a video -------------------------------------------------------------


@pytest.mark.asyncio
async def test_probing_a_video_returns_the_probe_after_checking_it(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    probed = ltx_video_vfx_base.VideoProbe(1920, 1080, 100, 4.0, 25.0, codec_name="h264", format_name="mov,mp4")
    monkeypatch.setattr(node, "_probe_video", lambda _url: probed)

    assert await node._probe_and_check_video("https://example.com/in.mp4") is probed


@pytest.mark.asyncio
async def test_probing_a_video_names_the_nodes_action_when_none_is_connected() -> None:
    with pytest.raises(core_types.NodeError, match="Connect a video to 'input video' to composite"):
        await _node()._probe_and_check_video(None)
    with pytest.raises(core_types.NodeError, match="Connect a video to 'input video' to edit"):
        await ltx_video_shot_edit.LTXVideoShotEdit(name="Edit")._probe_and_check_video(None)


@pytest.mark.asyncio
async def test_probing_a_video_returns_none_when_it_cannot_be_probed(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    monkeypatch.setattr(node, "_probe_video", lambda _url: None)

    assert await node._probe_and_check_video("https://example.com/in.mp4") is None


@pytest.mark.asyncio
async def test_probing_a_video_rejects_one_over_the_nodes_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    monkeypatch.setattr(node, "_probe_video", lambda _url: ltx_video_vfx_base.VideoProbe(1920, 1080, 100, 30.0, 25.0))

    with pytest.raises(core_types.NodeError, match="up to 20s"):
        await node._probe_and_check_video("https://example.com/in.mp4")


# --- request size -----------------------------------------------------------------------------


def test_request_under_the_limit_passes() -> None:
    ltx_video_compositing.LTXVideoCompositing._check_request_size({"video_uri": "https://example.com/in.mp4"})


def test_request_size_limit_is_32_binary_megabytes() -> None:
    assert ltx_video_vfx_base.MAX_REQUEST_BODY_BYTES == 32 * 1024 * 1024
    overhead = len(json.dumps({"video_uri": ""}).encode())

    # A body of exactly the limit passes, and one byte more is rejected.
    ltx_video_compositing.LTXVideoCompositing._check_request_size(
        {"video_uri": "A" * (ltx_video_vfx_base.MAX_REQUEST_BODY_BYTES - overhead)}
    )
    with pytest.raises(core_types.NodeError, match="over LTX's 32 MB limit"):
        ltx_video_compositing.LTXVideoCompositing._check_request_size(
            {"video_uri": "A" * (ltx_video_vfx_base.MAX_REQUEST_BODY_BYTES - overhead + 1)}
        )


# --- proxy submission -------------------------------------------------------------------------


def test_waits_longer_than_the_proxys_url_download_for_the_create_call() -> None:
    assert ltx_video_compositing.LTXVideoCompositing.SUBMIT_TIMEOUT_SECONDS == 200


# --- direct download is off ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "node_class", [ltx_video_compositing.LTXVideoCompositing, ltx_video_shot_edit.LTXVideoShotEdit]
)
def test_direct_download_is_not_offered(node_class: type[ltx_video_vfx_base.LTXVideoVfxBase]) -> None:
    node = node_class(name="Node")

    assert node_class.SUPPORTS_DIRECT_DOWNLOAD is False
    assert node.get_parameter_by_name("direct_download") is None
    assert node._direct_download_enabled() is False
    assert not hasattr(ltx_video_vfx_base.LTXVideoVfxBase, "_direct_download_result_urls") or (
        ltx_video_vfx_base.LTXVideoVfxBase._direct_download_result_urls
        is griptape_proxy_node.GriptapeProxyNode._direct_download_result_urls
    )


# --- probing ------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "node_class", [ltx_video_compositing.LTXVideoCompositing, ltx_video_shot_edit.LTXVideoShotEdit]
)
async def test_the_video_is_probed_once_per_payload(
    node_class: type[ltx_video_vfx_base.LTXVideoVfxBase], monkeypatch: pytest.MonkeyPatch
) -> None:
    node = node_class(name="Node")
    probe = mock.Mock(return_value=ltx_video_vfx_base.VideoProbe(1920, 1080, 48, 2.0, 24.0))
    monkeypatch.setattr(node, "_probe_video", probe)
    monkeypatch.setattr(node, "_upload_video_to_public_url", mock.AsyncMock(return_value="https://x.example/v.mp4"))
    node.set_parameter_value("video", artifacts.VideoUrlArtifact("https://example.com/in.mp4"))
    node.set_parameter_value("prompt", "Replace the mug.")
    if node_class is ltx_video_shot_edit.LTXVideoShotEdit:
        node.set_parameter_value("keyframe_images", [artifacts.ImageUrlArtifact("https://cdn.example.com/a.png")])

    await node._build_payload()

    assert probe.call_count == 1


# --- lifecycle and errors ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_process_generation_cleans_up_uploads_even_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    cleanup = mock.AsyncMock()
    monkeypatch.setattr(node, "_cleanup_video_uploads", cleanup)
    monkeypatch.setattr(
        ltx_video_vfx_base.proxy.GriptapeProxyNode,
        "_process_generation",
        mock.AsyncMock(side_effect=RuntimeError("boom")),
    )

    with pytest.raises(RuntimeError, match="boom"):
        await node._process_generation()

    cleanup.assert_awaited_once()


def test_user_facing_build_errors_are_shown_without_a_prefix() -> None:
    node = _node()

    # With nothing connected to the failure output, the error is re-raised after the status is set.
    with pytest.raises(core_types.NodeError):
        node._handle_payload_build_error(core_types.NodeError("Connect a video to 'input video' to composite."))

    assert node.parameter_output_values["video_url"] is None
    assert node.get_parameter_value("result_details") == "Connect a video to 'input video' to composite."
    assert node.get_parameter_value("was_successful") is False


def test_other_build_errors_keep_the_proxy_prefix() -> None:
    node = _node()

    with pytest.raises(RuntimeError, match="boom"):
        node._handle_payload_build_error(RuntimeError("boom"))

    assert node.get_parameter_value("result_details") == "Failed to build the request: boom"


@pytest.mark.asyncio
async def test_parse_result_saves_the_hosted_video(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    save = mock.AsyncMock(return_value=True)
    monkeypatch.setattr(node, "_save_generated_media", save)

    await node._parse_result({}, "gen-1")

    assert save.call_args.args[:2] == ("gen-1", "video_url")
    assert save.call_args.kwargs["action"] == "composited"


# --- exact and estimated measurements -----------------------------------------------------------


def _probe_of(stream: dict[str, Any], fmt: dict[str, Any] | None = None) -> ltx_video_vfx_base.VideoProbe:
    probed = parse_probe_output({"streams": [{"width": 1920, "height": 1080, **stream}], "format": fmt or {}})
    assert probed is not None
    return probed


def _limit_nodes() -> list[ltx_video_vfx_base.LTXVideoVfxBase]:
    nodes: list[ltx_video_vfx_base.LTXVideoVfxBase] = [
        ltx_video_compositing.LTXVideoCompositing(name="Comp"),
        ltx_video_shot_edit.LTXVideoShotEdit(name="Edit"),
    ]
    for node in nodes:
        node.status_component = mock.MagicMock()
    return nodes


def _shown(node: ltx_video_vfx_base.LTXVideoVfxBase) -> str:
    return "\n".join(node._run_warnings)


def test_a_count_that_agrees_with_the_duration_is_exact() -> None:
    probed = _probe_of({"nb_frames": "240", "duration": "10.0", "avg_frame_rate": "24/1"})

    assert (probed.frames, probed.frames_exact, probed.duration_exact) == (240, True, True)


def test_a_count_within_a_frame_of_the_duration_is_still_exact() -> None:
    probed = _probe_of({"nb_frames": "241", "duration": "10.0", "avg_frame_rate": "24/1"})

    assert (probed.frames, probed.frames_exact) == (241, True)


def test_a_stream_copy_trim_that_decodes_to_241_frames_is_an_estimate_of_242() -> None:
    # nb_frames counts samples an edit list hides (410); 10.07 s at 24 fps is 241.68, which rounds to 242.
    probed = _probe_of({"nb_frames": "410", "duration": "10.07", "avg_frame_rate": "24/1"})

    assert (probed.frames, probed.frames_exact) == (242, False)
    assert probed.duration_exact is True


def test_a_count_worked_out_from_a_duration_alone_is_an_estimate() -> None:
    probed = _probe_of({"duration": "10.0", "avg_frame_rate": "24/1"})

    assert (probed.frames, probed.frames_exact) == (240, False)


def test_a_count_with_no_duration_is_exact_and_gives_an_estimated_duration() -> None:
    probed = _probe_of({"nb_frames": "240", "avg_frame_rate": "24/1"})

    assert (probed.frames, probed.frames_exact) == (240, True)
    assert (probed.duration_seconds, probed.duration_exact) == (10.0, False)


def test_a_single_stream_containers_duration_is_exact() -> None:
    probed = _probe_of({"nb_frames": "240", "avg_frame_rate": "24/1"}, {"duration": "10.0", "nb_streams": 1})

    assert (probed.duration_seconds, probed.duration_exact, probed.frames_exact) == (10.0, True, True)


def test_a_duration_read_from_a_tag_is_an_estimate_and_so_is_the_count_it_gives() -> None:
    probed = _probe_of({"avg_frame_rate": "24/1", "tags": {"DURATION": "00:00:10.000000000"}})

    assert (probed.duration_seconds, probed.duration_exact) == (10.0, False)
    assert (probed.frames, probed.frames_exact) == (240, False)


def test_an_mkv_with_a_one_second_start_offset_is_not_one_second_too_long() -> None:
    # The tag holds the end timestamp, 21 s, for a clip that starts at 1 s and lasts 20 s.
    stream = {"avg_frame_rate": "24/1", "start_time": "1.000000", "tags": {"DURATION": "00:00:21.000000000"}}
    probed = _probe_of(stream, {"duration": "21.023", "nb_streams": 2})

    assert probed.duration_seconds == pytest.approx(20.0)
    assert probed.frames == 480
    comp, edit = _limit_nodes()
    comp._check_limits(probed)
    assert comp._run_warnings == []


def test_an_mkv_with_a_one_second_start_offset_is_not_rejected_by_shot_edit_for_its_count() -> None:
    # 240 frames decode from 1 s to 11 s, and the tag says 11 s. The count is 240, not 264.
    stream = {"avg_frame_rate": "24/1", "start_time": "1.000000", "tags": {"DURATION": "00:00:11.000000000"}}
    probed = _probe_of(stream, {"duration": "11.023", "nb_streams": 2})
    _, edit = _limit_nodes()

    edit._check_limits(probed)

    assert (probed.frames, edit._run_warnings) == (240, [])


@pytest.mark.parametrize(
    ("average", "real", "uncertain", "variable"),
    [
        ("24/1", "24/1", False, False),
        ("30000/1001", "30000/1001", False, False),
        # A dropped frame in a 24 fps clip: the average is 23.9, the real rate 24.
        ("239/10", "24/1", True, False),
        ("7200/239", "30/1", True, False),
        # Field-coded and soft-telecined video have timing that is certain.
        ("30000/1001", "60000/1001", False, False),
        ("24000/1001", "30000/1001", False, False),
        ("60/1", "100/1", True, True),
        ("0/0", "24/1", False, False),
        ("24/1", "0/0", False, False),
    ],
)
def test_frame_timing_is_uncertain_when_the_readings_disagree(
    average: str, real: str, *, uncertain: bool, variable: bool
) -> None:
    probed = _probe_of({"nb_frames": "48", "avg_frame_rate": average, "r_frame_rate": real})

    assert probed.frame_timing_uncertain is uncertain
    assert probed.variable_frame_rate is variable


def test_the_average_frame_rate_is_kept_beside_the_nominal_one() -> None:
    probed = _probe_of({"nb_frames": "48", "avg_frame_rate": "60/1", "r_frame_rate": "100/1"})

    assert (probed.frame_rate, probed.average_frame_rate) == (100.0, 60.0)


# --- limits on estimates are warnings -----------------------------------------------------------


def test_a_frame_count_over_the_cap_is_rejected_when_exact_and_warned_about_when_estimated() -> None:
    _, edit = _limit_nodes()
    exact = _probe_of({"nb_frames": "242", "duration": "10.083333", "avg_frame_rate": "24/1"})
    with pytest.raises(core_types.NodeError, match="has 242 frames, but shot edit accepts up to 241"):
        edit._check_limits(exact)

    trimmed = _probe_of({"nb_frames": "410", "duration": "10.07", "avg_frame_rate": "24/1"})
    edit._check_limits(trimmed)

    assert "about 242 frames" in _shown(edit)
    assert "LTX decides" in _shown(edit)


def test_the_compositing_frame_cap_follows_the_same_rule() -> None:
    comp, _ = _limit_nodes()
    exact = _probe_of({"nb_frames": "762", "duration": "15.0", "avg_frame_rate": "50.8/1"})
    with pytest.raises(core_types.NodeError, match="accepts up to 761"):
        comp._check_limits(exact)

    estimated = _probe_of({"duration": "15.24", "avg_frame_rate": "50/1"})
    comp._check_limits(estimated)

    assert "about 762 frames" in _shown(comp)


def test_a_duration_over_20_seconds_is_rejected_when_exact_and_warned_about_when_estimated() -> None:
    comp, _ = _limit_nodes()
    with pytest.raises(core_types.NodeError, match="25.0s long, but compositing accepts up to 20s"):
        comp._check_limits(_probe_of({"nb_frames": "600", "duration": "25.0", "avg_frame_rate": "24/1"}))

    tag_only = _probe_of({"nb_frames": "600", "avg_frame_rate": "24/1", "tags": {"DURATION": "00:00:25.000000000"}})
    comp._check_limits(tag_only)

    assert "about 25.0s long" in _shown(comp)


def test_a_clip_inside_the_limits_gets_no_warning() -> None:
    for node in _limit_nodes():
        node._check_limits(_probe_of({"nb_frames": "120", "duration": "5.0", "avg_frame_rate": "24/1"}))
        assert node._run_warnings == []


# --- frame rate range ---------------------------------------------------------------------------


def test_a_60_fps_clip_with_a_1_100_time_base_is_not_rejected_as_100_fps() -> None:
    # r_frame_rate reads 100, the average 60. Compositing accepts 20-60, and 60 is in range.
    comp, _ = _limit_nodes()
    probed = _probe_of({"nb_frames": "120", "duration": "2.0", "avg_frame_rate": "60/1", "r_frame_rate": "100/1"})

    comp._check_video_input(probed)

    assert "variable frame rate" in _shown(comp)


def test_a_clip_with_no_reading_in_range_is_rejected() -> None:
    comp, edit = _limit_nodes()
    both_high = _probe_of({"nb_frames": "120", "duration": "2.0", "avg_frame_rate": "75/1", "r_frame_rate": "100/1"})
    with pytest.raises(core_types.NodeError, match="is 100.00 fps, but compositing accepts 20-60 fps"):
        comp._check_limits(both_high)

    average_in_range_for_comp_only = _probe_of(
        {"nb_frames": "120", "duration": "2.0", "avg_frame_rate": "60/1", "r_frame_rate": "100/1"}
    )
    with pytest.raises(core_types.NodeError, match="shot edit accepts 20-30 fps"):
        edit._check_limits(average_in_range_for_comp_only)


@pytest.mark.parametrize("rate", ["19/1", "61/1"])
def test_a_constant_rate_out_of_range_is_rejected(rate: str) -> None:
    comp, _ = _limit_nodes()

    with pytest.raises(core_types.NodeError, match="20-60 fps"):
        comp._check_limits(_probe_of({"nb_frames": "120", "avg_frame_rate": rate, "r_frame_rate": rate}))


def test_a_clip_whose_readings_are_unknown_is_not_judged_on_frame_rate() -> None:
    comp, _ = _limit_nodes()

    comp._check_limits(_probe_of({"nb_frames": "120"}))


def test_the_average_in_range_rescues_a_slightly_high_real_rate() -> None:
    # Average 29.9 and real 30.4 for a 20-30 fps endpoint: the average is in range.
    _, edit = _limit_nodes()

    edit._check_limits(_probe_of({"nb_frames": "100", "avg_frame_rate": "299/10", "r_frame_rate": "304/10"}))


def _png_encoded(width: int, height: int) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


@pytest.mark.parametrize(
    ("size", "accepted"),
    [
        ((1600, 900), True),
        # Exactly 1% wider or narrower is inside the limit; a float comparison rejected the wider one.
        ((1616, 900), True),
        ((1584, 900), True),
        ((1617, 900), False),
        ((1583, 900), False),
        ((900, 1600), False),
    ],
)
def test_the_aspect_ratio_limit_is_exactly_one_percent(size: tuple[int, int], accepted: bool) -> None:
    check = ltx_video_vfx_base.LTXVideoVfxBase._check_image_aspect_ratio
    encoded = _png_encoded(*size)

    if accepted:
        check(encoded, (1600, 900), label="keyframe image 1")
    else:
        with pytest.raises(core_types.NodeError, match="within 1%"):
            check(encoded, (1600, 900), label="keyframe image 1")
