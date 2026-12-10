import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from griptape_nodes.retained_mode.events.static_file_events import CreateStaticFileDownloadUrlFromPathResultSuccess

from griptape_nodes_library.media import browser_url, local_files, validate_url


@pytest.fixture
def resolve_to_abs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(local_files.File, "resolve", lambda self: "/abs/clip.wav")


@pytest.mark.parametrize("location", ["", "http://x/a.png", "https://x/a.png", "data:image/png;base64,AAAA"])
def test_browser_urls_pass_through(location: str) -> None:
    assert browser_url(location) == location


@pytest.mark.usefixtures("resolve_to_abs")
def test_local_file_gets_the_static_server_url(monkeypatch: pytest.MonkeyPatch) -> None:
    success = CreateStaticFileDownloadUrlFromPathResultSuccess.__new__(CreateStaticFileDownloadUrlFromPathResultSuccess)
    success.url = "http://localhost:8124/static/clip.wav"
    monkeypatch.setattr(local_files.GriptapeNodes, "handle_request", lambda *_: success)
    assert browser_url("{outputs}/clip.wav") == "http://localhost:8124/static/clip.wav"


@pytest.mark.usefixtures("resolve_to_abs")
def test_failed_lookup_returns_the_location_or_the_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(local_files.GriptapeNodes, "handle_request", lambda *_: SimpleNamespace(result_details="no"))
    assert browser_url("{outputs}/clip.wav") == "{outputs}/clip.wav"
    assert browser_url("{outputs}/clip.wav", fallback="") == ""


def test_lookup_error_is_logged_not_raised(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    def boom(_self: object) -> str:
        msg = "no project"
        raise RuntimeError(msg)

    monkeypatch.setattr(local_files.File, "resolve", boom)
    with caplog.at_level(logging.WARNING, logger="griptape_nodes"):
        assert browser_url("clip.wav", node_name="Trim Audio") == "clip.wav"
    assert "no project" in caplog.text
    assert "Trim Audio: " in caplog.text


def test_warn_false_logs_at_debug(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(local_files.GriptapeNodes, "handle_request", lambda *_: SimpleNamespace(result_details="no"))
    with caplog.at_level(logging.DEBUG, logger="griptape_nodes"):
        assert browser_url("{outputs}/clip.wav", fallback="", warn=False) == ""
    assert [record.levelno for record in caplog.records] == [logging.DEBUG]


def _capture_requests(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    sent: list[str] = []

    def fake_handle_request(request: object) -> object:
        sent.append(request.file_path)  # type: ignore[attr-defined]
        return SimpleNamespace(result_details="no")

    monkeypatch.setattr(local_files.GriptapeNodes, "handle_request", fake_handle_request)
    return sent


@pytest.mark.usefixtures("resolve_to_abs")
def test_macro_path_is_handed_to_the_engine_as_given(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _capture_requests(monkeypatch)
    browser_url("{outputs}/clip.wav")
    assert sent == ["{outputs}/clip.wav"]


@pytest.mark.usefixtures("resolve_to_abs")
@pytest.mark.parametrize("location", ["clip.wav", "photo{1.wav"])
def test_plain_path_is_resolved_before_the_engine_sees_it(monkeypatch: pytest.MonkeyPatch, location: str) -> None:
    sent = _capture_requests(monkeypatch)
    browser_url(location)
    assert sent == ["/abs/clip.wav"]


@pytest.mark.parametrize(("fallback", "expected"), [(None, ""), ("x", "x")])
def test_non_string_location_returns_the_fallback(fallback: str | None, expected: str) -> None:
    assert browser_url(b"bytes", fallback=fallback) == expected


@pytest.mark.parametrize(
    ("url", "valid"),
    [
        ("https://x/a.mp4", True),
        ("file://host/a.mp4", True),
        ("relative/a.mp4", False),
        ("ftp://x/a.mp4", False),
    ],
)
def test_validate_url(url: str, *, valid: bool) -> None:
    assert validate_url(url) is valid


def test_validate_url_accepts_an_absolute_path(tmp_path: Path) -> None:
    assert validate_url(str(tmp_path / "a.mp4")) is True


@pytest.mark.usefixtures("resolve_to_abs")
def test_refresh_sends_an_http_url_to_the_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _capture_requests(monkeypatch)
    assert browser_url("http://localhost:1/a.png") == "http://localhost:1/a.png"
    assert sent == []
    browser_url("http://localhost:1/a.png", refresh=True)
    assert sent == ["/abs/clip.wav"]
    assert browser_url("data:image/png;base64,AAAA", refresh=True) == "data:image/png;base64,AAAA"


@pytest.mark.usefixtures("resolve_to_abs")
def test_file_uri_reaches_the_engine_undecoded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sent = _capture_requests(monkeypatch)
    uri = (tmp_path / "photo{1.png").as_uri()
    browser_url(uri)
    assert sent == [uri]
