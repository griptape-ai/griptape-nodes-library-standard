from __future__ import annotations

import ast
import importlib
import inspect
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from griptape_nodes_library.image.flux_2_image_generation import Flux2ImageGeneration
from griptape_nodes_library.proxy import get_proxy_api_key_provider_config


def _iter_proxy_node_classes() -> Iterator[tuple[str, str]]:
    """Yield every concrete GriptapeProxyNode subclass in the library, however deep.

    Some nodes derive from an intermediate abstract base (e.g. SeedanceProxyNode) rather than
    directly from GriptapeProxyNode, so the base names are resolved to a fixed point. Abstract
    bases are skipped: they cannot be instantiated and it's their concrete subclasses that owe
    the shared UI.
    """
    library_root = Path(__file__).parents[2] / "griptape_nodes_library"

    classes: list[tuple[str, str, set[str]]] = []
    for path in sorted(library_root.rglob("*.py")):
        module_rel_path = path.relative_to(library_root.parent)
        module_name = ".".join(module_rel_path.with_suffix("").parts)
        tree = ast.parse(path.read_text())

        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            # A base is written either bare (`Base`) or through its module (`module.Base`).
            base_names = {base.id for base in node.bases if isinstance(base, ast.Name)} | {
                base.attr for base in node.bases if isinstance(base, ast.Attribute)
            }
            classes.append((node.name, module_name, base_names))

    proxy_base_names = {"GriptapeProxyNode"}
    while True:
        matched = {name for name, _module, bases in classes if bases & proxy_base_names}
        if matched <= proxy_base_names:
            break
        proxy_base_names |= matched

    for class_name, module_name, base_names in classes:
        if not base_names & proxy_base_names:
            continue
        node_class = getattr(importlib.import_module(module_name), class_name)
        if inspect.isabstract(node_class):
            continue
        yield class_name, module_name


PROXY_NODE_CLASSES = tuple(_iter_proxy_node_classes())


@pytest.mark.parametrize(("class_name", "module_name"), PROXY_NODE_CLASSES)
def test_every_proxy_node_exposes_shared_byok_ui(class_name: str, module_name: str) -> None:
    provider_config = get_proxy_api_key_provider_config(class_name)
    module = importlib.import_module(module_name)
    node_class = getattr(module, class_name)
    node = node_class(name=class_name)

    api_key_provider_parameter = next(
        (parameter for parameter in node.parameters if parameter.name == "api_key_provider"), None
    )
    api_key_provider_message = node.get_message_by_name_or_element_id("api_key_provider_message")

    assert provider_config is not None
    assert api_key_provider_parameter is not None
    assert api_key_provider_message is not None
    assert api_key_provider_message.button_link == f"#settings-secrets?filter={provider_config.api_key_name}"


@pytest.mark.parametrize(("class_name", "module_name"), PROXY_NODE_CLASSES)
def test_every_proxy_node_warns_when_own_key_is_missing(
    class_name: str, module_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "griptape_nodes_library.proxy.proxy_auth_provider_parameter.get_secret",
        lambda _name, *, error_on_missing=True: None,  # noqa: ARG005
    )
    node_class = getattr(importlib.import_module(module_name), class_name)
    node = node_class(name=class_name)

    node.set_parameter_value("api_key_provider", value=True)

    assert node.get_message_by_name_or_element_id("api_key_provider_message").hide is False


@pytest.mark.asyncio
async def test_flux2_submission_keeps_proxy_bearer_auth_with_byok(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_request: dict[str, Any] = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, str]:
            return {"generation_id": "gen_123"}

    class FakeAsyncClient:
        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        async def post(self, url: str, json: dict[str, Any], headers: dict[str, str], timeout: int) -> FakeResponse:
            captured_request["url"] = url
            captured_request["json"] = json
            captured_request["headers"] = headers
            captured_request["timeout"] = timeout
            return FakeResponse()

    monkeypatch.setattr("griptape_nodes_library.proxy.griptape_proxy_node.httpx.AsyncClient", FakeAsyncClient)

    node = Flux2ImageGeneration(name="Flux2")
    node.register_user_auth_info("user-bfl-key")

    generation_id = await node._submit_generation(
        payload={"prompt": "test"},
        headers={"Authorization": "Bearer gt-cloud-key", "Content-Type": "application/json"},
        api_model_id="flux-2-pro",
    )

    assert generation_id == "gen_123"
    assert captured_request["headers"]["Authorization"] == "Bearer gt-cloud-key"
    assert captured_request["headers"]["X-GTC-PROXY-AUTH-INFO"] == "user-bfl-key"


def test_elide_base64_in_payload() -> None:
    """Test that _elide_base64_in_payload elides base64 data URIs and truncates long strings."""
    node = Flux2ImageGeneration(name="Flux2")

    # Test base64 data URI elision
    payload_with_data_uri = {
        "prompt": "test",
        "image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
    }
    elided = node._elide_base64_in_payload(payload_with_data_uri)
    assert "data:image/png;base64,[" in elided
    assert "chars]" in elided
    assert (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==" not in elided
    )

    # Test long string truncation (>100 chars)
    long_string = "a" * 150
    payload_with_long_string = {
        "prompt": "test",
        "long_field": long_string,
    }
    elided = node._elide_base64_in_payload(payload_with_long_string)
    assert "a" * 100 in elided
    assert "[150 chars total]" in elided
    assert long_string not in elided

    # Test short strings are preserved
    payload_with_short_string = {
        "prompt": "test",
        "short_field": "short",
    }
    elided = node._elide_base64_in_payload(payload_with_short_string)
    assert '"short"' in elided

    # Test nested structures
    payload_nested = {
        "prompt": "test",
        "nested": {
            "image": "data:image/jpeg;base64," + "b" * 200,
            "long_value": "c" * 120,
        },
        "list": ["data:image/png;base64," + "d" * 150, "e" * 110],
    }
    elided = node._elide_base64_in_payload(payload_nested)
    assert "data:image/jpeg;base64,[200 chars]" in elided
    assert "c" * 100 in elided
    assert "[120 chars total]" in elided
    assert "data:image/png;base64,[150 chars]" in elided
    assert "e" * 100 in elided
    assert "[110 chars total]" in elided
    # Ensure raw data is not in logs
    assert "b" * 200 not in elided
    assert "c" * 120 not in elided
    assert "d" * 150 not in elided
    assert "e" * 110 not in elided


@pytest.mark.asyncio
async def test_submit_generation_logs_sanitized_payload(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    captured_request: dict[str, Any] = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, str]:
            return {"generation_id": "gen_456"}

    class FakeAsyncClient:
        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        async def post(self, url: str, json: dict[str, Any], headers: dict[str, str], timeout: int) -> FakeResponse:
            captured_request["url"] = url
            captured_request["json"] = json
            captured_request["headers"] = headers
            captured_request["timeout"] = timeout
            return FakeResponse()

    monkeypatch.setattr("griptape_nodes_library.proxy.griptape_proxy_node.httpx.AsyncClient", FakeAsyncClient)

    node = Flux2ImageGeneration(name="Flux2")
    payload = {
        "prompt": "test",
        "image": "data:image/png;base64,RAW_IMAGE_BASE64_PAYLOAD",
        "nested": {"bytesBase64Encoded": "RAW_BYTES_BASE64_PAYLOAD"},
    }

    with caplog.at_level(logging.INFO, logger="griptape_nodes"):
        generation_id = await node._submit_generation(
            payload=payload,
            headers={"Authorization": "Bearer gt-cloud-key", "Content-Type": "application/json"},
            api_model_id="flux-2-pro",
        )

    assert generation_id == "gen_456"
    assert captured_request["json"] == payload
    assert "Request payload:" in caplog.text
    assert "RAW_IMAGE_BASE64_PAYLOAD" not in caplog.text
    assert "RAW_BYTES_BASE64_PAYLOAD" not in caplog.text


def test_the_wiring_test_covers_nodes_whose_base_is_written_through_its_module() -> None:
    """`LTXVideoLayoutToRender(ltx_video_vfx_base.LTXVideoVfxBase)` names its base through a module.

    A walk that followed only bare base names skipped these, so a missing customer-key registration went unseen.
    """
    covered = {class_name for class_name, _module in PROXY_NODE_CLASSES}

    assert {"LTXVideoCompositing", "LTXVideoShotEdit", "LTXVideoLayoutToRender"} <= covered
