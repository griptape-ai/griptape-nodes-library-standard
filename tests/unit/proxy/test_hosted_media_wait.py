"""A run waits a bounded time for hosted media; a Refresh checks once."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from griptape_nodes_library.image.flux_2_image_generation import Flux2ImageGeneration
from griptape_nodes_library.image.qwen_image_edit import QwenImageEdit
from griptape_nodes_library.image.qwen_image_generation import QwenImageGeneration
from griptape_nodes_library.proxy import griptape_proxy_node as proxy_module
from griptape_nodes_library.proxy.griptape_proxy_node import HOSTED_MEDIA_WAIT_SECONDS, GenerationIncompleteError
from griptape_nodes_library.proxy.provider_asset_access import ProxyCredential
from griptape_nodes_library.video.wan_image_to_video_generation import WanImageToVideoGeneration
from griptape_nodes_library.video.wan_text_to_video_generation import WanTextToVideoGeneration

GENERATION_ID = "gen-abc"
MEDIA_URL = "https://media.example.com/0.png"
HOSTED = {"artifacts": [{"index": 0, "kind": "image", "url": MEDIA_URL}]}
NOT_HOSTED = {"artifacts": []}


class _Clock:
    """Stands in for the event loop's sleep and the monotonic clock."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 0.0
        monkeypatch.setattr(proxy_module.asyncio, "sleep", self.sleep)
        monkeypatch.setattr(proxy_module.time, "monotonic", lambda: self.now)

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


class _Server:
    """Answers artifact lists and downloads in turn, repeating the last answer."""

    def __init__(self, lists: list[Any], downloads: list[Any] | None = None) -> None:
        self.lists = lists
        self.downloads = downloads or [b"media"]
        self.list_calls = 0

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/artifacts"):
            answer = self.lists[min(self.list_calls, len(self.lists) - 1)]
            self.list_calls += 1
        else:
            answer = self.downloads.pop(0) if len(self.downloads) > 1 else self.downloads[0]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            return httpx.Response(answer)
        if isinstance(answer, bytes):
            return httpx.Response(200, content=answer)
        return httpx.Response(200, json=answer)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    return _Clock(monkeypatch)


@pytest.fixture
def make_node(monkeypatch: pytest.MonkeyPatch) -> Callable[[_Server], Flux2ImageGeneration]:
    def make(server: _Server) -> Flux2ImageGeneration:
        client = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient", lambda: client(transport=httpx.MockTransport(server.handle)))
        monkeypatch.setattr(
            proxy_module,
            "resolve_proxy_credential",
            lambda _name: ProxyCredential(value="k", source="GT_CLOUD_API_KEY"),
        )
        node = Flux2ImageGeneration(name="Flux2")

        async def begin(_headers: dict[str, str]) -> str:
            node.parameter_output_values["generation_id"] = GENERATION_ID
            return GENERATION_ID

        saved = type("Saved", (), {"location": "outputs/0.png", "name": "0.png"})()
        dest = type("Dest", (), {"awrite_bytes": AsyncMock(return_value=saved)})()
        node._output_file = type("Output", (), {"build_file": lambda _self: dest})()  # type: ignore[assignment]
        node._begin_generation = begin  # type: ignore[method-assign]
        node._poll_generation_status = AsyncMock(return_value={"status": "COMPLETED"})  # type: ignore[method-assign]
        node._fetch_generation_result = AsyncMock(return_value={"status": "Ready"})  # type: ignore[method-assign]
        return node

    return make


@pytest.mark.asyncio
@pytest.mark.parametrize("first_answer", [NOT_HOSTED, 503, httpx.ConnectError("refused")])
@pytest.mark.usefixtures("clock")
async def test_run_picks_up_media_that_becomes_available(
    make_node: Callable[[_Server], Flux2ImageGeneration], first_answer: Any
) -> None:
    server = _Server([first_answer, first_answer, HOSTED])
    node = make_node(server)

    await node._process_generation()

    assert server.list_calls == 3
    assert node.parameter_output_values["image_url"].value == "outputs/0.png"
    assert node._execution_succeeded is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("clock")
async def test_run_lists_again_after_a_failed_download(make_node: Callable[[_Server], Flux2ImageGeneration]) -> None:
    # Two 503s exhaust the download's own single retry.
    server = _Server([HOSTED], downloads=[503, 503, b"media"])
    node = make_node(server)

    await node._process_generation()

    assert server.list_calls == 2
    assert node._execution_succeeded is True


@pytest.mark.asyncio
async def test_run_gives_up_after_the_wait_and_points_to_refresh(
    clock: _Clock, make_node: Callable[[_Server], Flux2ImageGeneration]
) -> None:
    node = make_node(_Server([NOT_HOSTED]))

    with pytest.raises(GenerationIncompleteError, match="Click the refresh icon"):
        await node._process_generation()

    # The service's own first retry comes a minute after the failure, so the wait must outlast it.
    assert 60 < clock.now <= HOSTED_MEDIA_WAIT_SECONDS
    assert node.parameter_output_values["generation_id"] == GENERATION_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [404, {"unexpected": True}])
async def test_run_fails_at_once_when_retrying_cannot_help(
    clock: _Clock, make_node: Callable[[_Server], Flux2ImageGeneration], answer: Any
) -> None:
    server = _Server([answer])
    node = make_node(server)

    with pytest.raises(GenerationIncompleteError):
        await node._process_generation()

    assert server.list_calls == 1
    assert clock.now == 0


@pytest.mark.asyncio
async def test_refresh_checks_once(clock: _Clock, make_node: Callable[[_Server], Flux2ImageGeneration]) -> None:
    server = _Server([NOT_HOSTED])
    node = make_node(server)

    await node._refresh_completed(GENERATION_ID)

    assert server.list_calls == 1
    assert clock.now == 0
    assert node._execution_succeeded is False


@pytest.mark.asyncio
async def test_cancelling_the_wait_clears_the_output_and_points_to_refresh(
    clock: _Clock, make_node: Callable[[_Server], Flux2ImageGeneration], monkeypatch: pytest.MonkeyPatch
) -> None:
    node = make_node(_Server([NOT_HOSTED]))
    node.parameter_output_values["image_url"] = "previous run"
    monkeypatch.setattr(clock, "sleep", AsyncMock(side_effect=asyncio.CancelledError))
    monkeypatch.setattr(proxy_module.asyncio, "sleep", clock.sleep)

    with pytest.raises(asyncio.CancelledError):
        await node._process_generation()

    assert node.parameter_output_values["image_url"] is None
    assert "Click the refresh icon" in node.parameter_output_values["result_details"]
    assert node.parameter_output_values["generation_id"] == GENERATION_ID


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "node_class", [QwenImageEdit, QwenImageGeneration, WanTextToVideoGeneration, WanImageToVideoGeneration]
)
async def test_failed_retrieval_keeps_the_id_refresh_reads(
    make_node: Callable[[_Server], Flux2ImageGeneration], node_class: type[Any]
) -> None:
    make_node(_Server([NOT_HOSTED]))
    node = node_class(name="Node")
    node.parameter_output_values["generation_id"] = GENERATION_ID

    await node._parse_result(
        {"request_id": "provider", "task_id": "provider", "task_status": "SUCCEEDED"}, GENERATION_ID
    )

    assert node._execution_succeeded is False
    assert node.parameter_output_values["generation_id"] == GENERATION_ID
