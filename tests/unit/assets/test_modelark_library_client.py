from __future__ import annotations

from typing import Any

import httpx
import pytest

import griptape_nodes_library.assets.modelark_library_client as client_module
from griptape_nodes_library.assets.modelark_library_client import (
    delete_modelark_asset,
    disambiguate_labels,
    fetch_modelark_groups,
    fetch_modelark_library,
    find_label_by_id,
)
from griptape_nodes_library.proxy.provider_asset_access import ProxyCredential


class _FakeResponse:
    def __init__(
        self, *, status_code: int = 200, json_body: Any = None, reason_phrase: str = "Error", raises: bool = False
    ) -> None:
        self.status_code = status_code
        self.reason_phrase = reason_phrase
        self._json_body = json_body
        self._raises = raises

    @property
    def is_error(self) -> bool:
        return self.status_code >= httpx.codes.BAD_REQUEST

    def json(self) -> Any:
        if self._raises:
            msg = "no JSON body"
            raise ValueError(msg)
        return self._json_body


@pytest.fixture
def credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_module, "resolve_auth_info", lambda _config: "auth-info")
    monkeypatch.setattr(
        client_module, "resolve_proxy_credential", lambda: ProxyCredential(value="gt-key", source="GT_CLOUD_API_KEY")
    )


class TestDisambiguateLabels:
    def test_unique_labels_pass_through(self) -> None:
        items = [{"id": "1", "name": "Alice"}, {"id": "2", "name": "Bob"}]
        labels, lookup = disambiguate_labels(
            items, label_fn=lambda i: i["name"], id_fn=lambda i: i["id"], extra_fn=lambda i: "x"
        )
        assert labels == ["Alice", "Bob"]
        assert lookup == {"Alice": ("1", "x"), "Bob": ("2", "x")}

    def test_duplicate_labels_get_an_id_suffix_on_both(self) -> None:
        items = [{"id": "aaaaa1", "name": "Portrait"}, {"id": "bbbbb2", "name": "Portrait"}]
        labels, lookup = disambiguate_labels(
            items, label_fn=lambda i: i["name"], id_fn=lambda i: i["id"], extra_fn=lambda i: "x"
        )
        assert len(labels) == 2
        assert len(set(labels)) == 2
        assert all(label.startswith("Portrait") for label in labels)
        assert set(lookup.values()) == {("aaaaa1", "x"), ("bbbbb2", "x")}


class TestFindLabelById:
    def test_finds_the_matching_label(self) -> None:
        lookup = {"Alice": ("1", "x"), "Bob": ("2", "x")}
        assert find_label_by_id(lookup, "2") == "Bob"

    def test_returns_none_when_absent(self) -> None:
        lookup = {"Alice": ("1", "x")}
        assert find_label_by_id(lookup, "missing") is None


class TestFetchModelarkGroups:
    def test_missing_secret_returns_an_error_without_a_network_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _raise(_config: Any) -> str:
            msg = "BYTEPLUS_ACCESS_KEY is not set."
            raise ValueError(msg)

        monkeypatch.setattr(client_module, "resolve_auth_info", _raise)
        monkeypatch.setattr(client_module.httpx, "get", lambda *_a, **_k: pytest.fail("must not touch the network"))

        items, error = fetch_modelark_groups()
        assert items is None
        assert error is not None
        assert "BYTEPLUS_ACCESS_KEY" in error

    def test_missing_proxy_credential_returns_an_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(client_module, "resolve_auth_info", lambda _config: "auth-info")
        monkeypatch.setattr(client_module, "resolve_proxy_credential", lambda: ProxyCredential(value=None))
        monkeypatch.setattr(client_module.httpx, "get", lambda *_a, **_k: pytest.fail("must not touch the network"))

        items, error = fetch_modelark_groups()
        assert items is None
        assert error is not None

    def test_success_returns_items(self, credentials: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            client_module.httpx, "get", lambda *_a, **_k: _FakeResponse(json_body={"items": [{"group_id": "g1"}]})
        )
        items, error = fetch_modelark_groups(group_type="AIGC")
        assert error is None
        assert items == [{"group_id": "g1"}]

    def test_request_failure_returns_an_error(self, credentials: None, monkeypatch: pytest.MonkeyPatch) -> None:
        def _raise_get(*_a: Any, **_k: Any) -> Any:
            msg = "boom"
            raise RuntimeError(msg)

        monkeypatch.setattr(client_module.httpx, "get", _raise_get)
        items, error = fetch_modelark_groups()
        assert items is None
        assert error is not None and "boom" in error

    def test_non_json_success_returns_an_error(self, credentials: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(client_module.httpx, "get", lambda *_a, **_k: _FakeResponse(raises=True))
        items, error = fetch_modelark_groups()
        assert items is None
        assert error == "Could not list ModelArk asset groups: the response was not JSON."


class TestFetchModelarkLibrary:
    def test_success_returns_the_payload(self, credentials: None, monkeypatch: pytest.MonkeyPatch) -> None:
        payload = {"items": [{"asset_id": "a1"}], "total": 1, "page": 1, "page_size": 10}
        monkeypatch.setattr(client_module.httpx, "get", lambda *_a, **_k: _FakeResponse(json_body=payload))

        result, error = fetch_modelark_library(group_type="AIGC")
        assert error is None
        assert result == payload

    def test_request_failure_returns_an_error(self, credentials: None, monkeypatch: pytest.MonkeyPatch) -> None:
        def _raise_get(*_a: Any, **_k: Any) -> Any:
            msg = "server exploded"
            raise RuntimeError(msg)

        monkeypatch.setattr(client_module.httpx, "get", _raise_get)
        result, error = fetch_modelark_library(group_type="AIGC")
        assert result is None
        assert error is not None and "server exploded" in error

    def test_non_json_success_returns_an_error(self, credentials: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(client_module.httpx, "get", lambda *_a, **_k: _FakeResponse(raises=True))
        result, error = fetch_modelark_library(group_type="AIGC")
        assert result is None
        assert error == "Could not list ModelArk assets: the response was not JSON."


class TestDeleteModelarkAsset:
    def test_success_returns_none(self, credentials: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(client_module.httpx, "delete", lambda *_a, **_k: _FakeResponse(status_code=204))
        assert delete_modelark_asset("a1") is None

    def test_not_found_is_reported_as_an_error_not_a_successful_delete(
        self, credentials: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The cloud answers 204 for an asset that was already gone; a 404 means the route itself failed."""
        monkeypatch.setattr(
            client_module.httpx, "delete", lambda *_a, **_k: _FakeResponse(status_code=httpx.codes.NOT_FOUND)
        )
        assert delete_modelark_asset("a1") is not None

    def test_server_error_returns_a_message(self, credentials: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            client_module.httpx,
            "delete",
            lambda *_a, **_k: _FakeResponse(status_code=httpx.codes.INTERNAL_SERVER_ERROR),
        )
        error = delete_modelark_asset("a1")
        assert error is not None

    def test_missing_credentials_returns_an_error_without_a_network_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(client_module, "resolve_proxy_credential", lambda: ProxyCredential(value=None))
        monkeypatch.setattr(client_module.httpx, "delete", lambda *_a, **_k: pytest.fail("must not touch the network"))
        error = delete_modelark_asset("a1")
        assert error is not None

    def test_asset_id_cannot_escape_its_path_segment(self, credentials: None, monkeypatch: pytest.MonkeyPatch) -> None:
        urls: list[str] = []

        def _delete(url: str, **_k: Any) -> _FakeResponse:
            urls.append(url)
            return _FakeResponse(status_code=204)

        monkeypatch.setattr(client_module.httpx, "delete", _delete)
        delete_modelark_asset("../groups/g1")
        assert urls[0].endswith("assets/library/..%2Fgroups%2Fg1")


class TestCloudErrorText:
    """The cloud sends `{"error": "..."}` on a failing response; that text must reach the badge."""

    def test_groups_surfaces_the_cloud_error_body(self, credentials: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            client_module.httpx,
            "get",
            lambda *_a, **_k: _FakeResponse(
                status_code=400, json_body={"error": "ModelArk rejected the request: bad project_name"}
            ),
        )
        _items, error = fetch_modelark_groups()
        assert error is not None
        assert "ModelArk rejected the request: bad project_name" in error

    def test_library_surfaces_the_cloud_error_body(self, credentials: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            client_module.httpx,
            "get",
            lambda *_a, **_k: _FakeResponse(status_code=403, json_body={"error": "no access to this project"}),
        )
        _result, error = fetch_modelark_library(group_type="AIGC")
        assert error is not None
        assert "no access to this project" in error

    def test_delete_surfaces_the_cloud_error_body(self, credentials: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            client_module.httpx,
            "delete",
            lambda *_a, **_k: _FakeResponse(status_code=400, json_body={"error": "asset is still processing"}),
        )
        error = delete_modelark_asset("a1")
        assert error is not None
        assert "asset is still processing" in error

    def test_falls_back_to_the_status_line_without_a_body(
        self, credentials: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            client_module.httpx,
            "get",
            lambda *_a, **_k: _FakeResponse(status_code=502, reason_phrase="Bad Gateway", raises=True),
        )
        _items, error = fetch_modelark_groups()
        assert error is not None
        assert "502" in error
        assert "Bad Gateway" in error

    def test_non_dict_error_field_falls_back_to_the_status_line(
        self, credentials: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            client_module.httpx,
            "get",
            lambda *_a, **_k: _FakeResponse(status_code=500, reason_phrase="Internal Server Error", json_body={}),
        )
        _items, error = fetch_modelark_groups()
        assert error is not None
        assert "500" in error
