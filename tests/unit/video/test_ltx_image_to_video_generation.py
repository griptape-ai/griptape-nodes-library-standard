"""LTX Image to Video: input and last-frame images are checked against LTX's limits, then uploaded or inlined."""

from __future__ import annotations

import base64
from unittest import mock

import pytest
from griptape_nodes.exe_types.core_types import NodeError

from griptape_nodes_library.proxy import griptape_proxy_node
from griptape_nodes_library.video import ltx_image_to_video_generation
from griptape_nodes_library.video.ltx_image_to_video_generation import LTXImageToVideoGeneration
from griptape_nodes_library.video.ltx_video_vfx_base import MAX_IMAGE_DATA_URI_SIZE_BYTES, MAX_IMAGE_FILE_SIZE_BYTES

UPLOADED_URL = "https://storage.example.com/bucket/still.png?sig=1"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _node() -> LTXImageToVideoGeneration:
    node = LTXImageToVideoGeneration(name="I2V")
    node.set_parameter_value("prompt", "a slow pan")
    node.set_parameter_value("image", "{outputs}/first.png")
    return node


def _data_uri(decoded_size: int) -> str:
    data = PNG_MAGIC + b"\0" * (decoded_size - len(PNG_MAGIC))
    return "data:image/png;base64," + base64.b64encode(data).decode()


def _read_images_as(monkeypatch: pytest.MonkeyPatch, data_uri: str) -> None:
    monkeypatch.setattr(ltx_image_to_video_generation, "prepare_media_data_uri", mock.AsyncMock(return_value=data_uri))


def _upload_returns(
    monkeypatch: pytest.MonkeyPatch, node: LTXImageToVideoGeneration, url: str | None
) -> mock.AsyncMock:
    upload = mock.AsyncMock(return_value=url)
    monkeypatch.setattr(node, "_upload_media_to_public_url", upload)
    return upload


@pytest.mark.asyncio
async def test_uploaded_images_are_sent_by_url(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    node.set_parameter_value("last_frame", "{outputs}/last.png")
    _upload_returns(monkeypatch, node, UPLOADED_URL)
    _read_images_as(monkeypatch, _data_uri(MAX_IMAGE_DATA_URI_SIZE_BYTES + 1))

    payload = await node._build_payload()

    assert payload["image_uri"] == UPLOADED_URL
    assert payload["last_frame_uri"] == UPLOADED_URL


@pytest.mark.asyncio
async def test_data_uri_image_at_the_limit_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    _upload_returns(monkeypatch, node, None)
    data_uri = _data_uri(MAX_IMAGE_DATA_URI_SIZE_BYTES)
    _read_images_as(monkeypatch, data_uri)

    payload = await node._build_payload()

    assert payload["image_uri"] == data_uri
    assert "last_frame_uri" not in payload


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parameter", "label"),
    [("image", "Input Image"), ("last_frame", "Last Frame Image")],
)
async def test_data_uri_image_over_the_limit_is_rejected_before_submitting(
    monkeypatch: pytest.MonkeyPatch, parameter: str, label: str
) -> None:
    node = _node()
    node.set_parameter_value("last_frame", "{outputs}/last.png")
    _upload_returns(monkeypatch, node, None)
    small = _data_uri(1024)
    large = _data_uri(MAX_IMAGE_DATA_URI_SIZE_BYTES + 1)

    async def prepare(image_input: str, **_: object) -> str:
        oversized = "first" if parameter == "image" else "last"
        return large if oversized in image_input else small

    monkeypatch.setattr(ltx_image_to_video_generation, "prepare_media_data_uri", prepare)

    with pytest.raises(ValueError, match=f"The image in '{label}' is .* up to 7 MB encoded"):
        await node._build_payload()


@pytest.mark.asyncio
async def test_missing_image_is_rejected_without_uploading(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    node.set_parameter_value("image", None)
    upload = _upload_returns(monkeypatch, node, UPLOADED_URL)

    with pytest.raises(ValueError, match="Connect an image to 'Input Image'"):
        await node._build_payload()

    upload.assert_not_called()


@pytest.mark.asyncio
async def test_invalid_settings_are_rejected_without_uploading(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    node.set_parameter_value("prompt", "  ")
    upload = _upload_returns(monkeypatch, node, UPLOADED_URL)

    with pytest.raises(ValueError, match="'Prompt' is empty"):
        await node._build_payload()

    upload.assert_not_called()


@pytest.mark.asyncio
async def test_image_over_15_mb_is_rejected_without_uploading(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    upload = _upload_returns(monkeypatch, node, UPLOADED_URL)
    _read_images_as(monkeypatch, _data_uri(MAX_IMAGE_FILE_SIZE_BYTES + 1))

    with pytest.raises(ValueError, match="over LTX's 15 MB limit for images"):
        await node._build_payload()

    upload.assert_not_called()


@pytest.mark.asyncio
async def test_a_public_image_url_is_sent_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    node.set_parameter_value("image", "https://cdn.example.com/still.png")
    upload = _upload_returns(monkeypatch, node, UPLOADED_URL)

    payload = await node._build_payload()

    assert payload["image_uri"] == "https://cdn.example.com/still.png"
    upload.assert_not_called()


@pytest.mark.asyncio
async def test_uploads_are_cleaned_up_when_generation_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    cleanup = mock.AsyncMock()
    monkeypatch.setattr(node, "_cleanup_video_uploads", cleanup)
    monkeypatch.setattr(
        griptape_proxy_node.GriptapeProxyNode, "_process_generation", mock.AsyncMock(side_effect=RuntimeError("boom"))
    )

    with pytest.raises(RuntimeError, match="boom"):
        await node._process_generation()

    cleanup.assert_awaited_once()


@pytest.mark.asyncio
async def test_an_unsupported_format_is_rejected_without_uploading(monkeypatch: pytest.MonkeyPatch) -> None:
    node = _node()
    upload = _upload_returns(monkeypatch, node, UPLOADED_URL)
    _read_images_as(monkeypatch, "data:image/gif;base64," + base64.b64encode(b"GIF89a" + b"\0" * 64).decode())

    with pytest.raises(NodeError, match="isn't a PNG, JPEG or WEBP file"):
        await node._build_payload()

    upload.assert_not_called()
