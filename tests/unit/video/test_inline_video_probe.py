"""The probe source for an inline (data URI) video: a bounded temporary file that is always cleaned up."""

from __future__ import annotations

import base64
import pathlib
import tempfile

import pytest

from griptape_nodes_library.video import inline_video_probe

CLIP = b"clip-bytes" * 1000


@pytest.fixture
def scratch(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Make every temporary file or directory land in a folder the test can list."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


def _data_uri(data: bytes) -> str:
    return "data:video/mp4;base64," + base64.b64encode(data).decode()


def test_a_path_or_url_is_passed_through_untouched(scratch: pathlib.Path) -> None:
    with inline_video_probe.probe_source("/clips/in.mp4") as source:
        assert source == "/clips/in.mp4"
    with inline_video_probe.probe_source("https://example.com/in.mp4") as source:
        assert source == "https://example.com/in.mp4"
    assert list(scratch.iterdir()) == []


def test_a_data_uri_is_read_from_a_file_that_is_removed_afterwards(scratch: pathlib.Path) -> None:
    with inline_video_probe.probe_source(_data_uri(CLIP)) as source:
        assert not source.startswith("data:")
        assert pathlib.Path(source).read_bytes() == CLIP

    assert list(scratch.iterdir()) == []


def test_the_file_is_removed_when_the_probe_fails(scratch: pathlib.Path) -> None:
    with pytest.raises(RuntimeError), inline_video_probe.probe_source(_data_uri(CLIP)):
        raise RuntimeError

    assert list(scratch.iterdir()) == []


@pytest.mark.parametrize("payload", ["QUJDRA=", "A"])
def test_a_payload_that_does_not_decode_creates_nothing(scratch: pathlib.Path, payload: str) -> None:
    # Bad padding used to leave an empty file, because the file was opened before the payload was decoded.
    with (
        pytest.raises(ValueError, match="padding|Incorrect|Invalid"),
        inline_video_probe.probe_source(f"data:video/mp4;base64,{payload}"),
    ):
        pytest.fail("the block must not run")

    assert list(scratch.iterdir()) == []


def test_a_failed_write_leaves_nothing_behind(scratch: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(self: pathlib.Path, data: bytes) -> int:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(pathlib.Path, "write_bytes", fail)

    with pytest.raises(OSError, match="No space"), inline_video_probe.probe_source(_data_uri(CLIP)):
        pytest.fail("the block must not run")

    assert list(scratch.iterdir()) == []


def test_a_data_uri_that_is_not_base64_or_is_too_large_is_refused(
    scratch: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        pytest.raises(ValueError, match="Not a base64 data URI"),
        inline_video_probe.probe_source("data:video/mp4,abc"),
    ):
        pytest.fail("the block must not run")

    monkeypatch.setattr(inline_video_probe, "MAX_INLINE_PROBE_BYTES", 10)
    with (
        pytest.raises(ValueError, match="too large"),
        inline_video_probe.probe_source("data:video/mp4;base64," + "A" * 11),
    ):
        pytest.fail("the block must not run")

    assert list(scratch.iterdir()) == []
