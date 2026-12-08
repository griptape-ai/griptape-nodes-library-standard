from __future__ import annotations

from typing import Any

import pytest

import griptape_nodes_library.video.modelark_asset_library as asset_library_module
from griptape_nodes_library.assets import get_provider_asset_byok, get_provider_asset_kind, get_registered_asset_id
from griptape_nodes_library.video.modelark_asset_library import ModelArkAssetLibrary


def _item(asset_id: str, name: str, *, asset_type: str = "Image", status: str = "Active") -> dict[str, Any]:
    return {
        "asset_id": asset_id,
        "name": name,
        "asset_type": asset_type,
        "status": status,
        "moderation_strategy": "Default",
        "preview_url": f"https://example.com/{asset_id}",
    }


def _library_payload(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {"items": items, "total": len(items), "page": 1, "page_size": 10}


@pytest.fixture
def credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `_has_credentials()` report both secrets set, without touching real secrets."""
    monkeypatch.setattr(asset_library_module, "get_secret", lambda _name, *, error_on_missing=False: "secret-value")  # noqa: ARG005


@pytest.fixture
def stub_fetches(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Replace the network calls with counters so tests never touch the network."""
    calls = {"groups": 0, "library": 0, "delete": 0}

    def _groups(*, group_type: str | None = None) -> tuple[list[dict[str, Any]], None]:  # noqa: ARG001
        calls["groups"] += 1
        return [], None

    def _library(**_kwargs: Any) -> tuple[dict[str, Any], None]:
        calls["library"] += 1
        return _library_payload([]), None

    def _delete(_asset_id: str) -> None:
        calls["delete"] += 1
        return None

    monkeypatch.setattr(asset_library_module, "fetch_modelark_groups", _groups)
    monkeypatch.setattr(asset_library_module, "fetch_modelark_library", _library)
    monkeypatch.setattr(asset_library_module, "delete_modelark_asset", _delete)
    return calls


class TestCredentialsBadge:
    def test_missing_credentials_shows_a_badge_by_default(self) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        message = node.get_message_by_name_or_element_id(asset_library_module._CREDENTIALS_MESSAGE_NAME)
        assert message is not None
        assert message.authored_ui_options().get("hide") is not True

    def test_credentials_present_hides_the_badge(self, credentials: None) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        message = node.get_message_by_name_or_element_id(asset_library_module._CREDENTIALS_MESSAGE_NAME)
        assert message is not None
        assert message.authored_ui_options().get("hide") is True

    def test_refresh_without_credentials_makes_no_request(self, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._refresh()
        assert stub_fetches["groups"] == 0
        assert stub_fetches["library"] == 0


class TestFetchTiming:
    def test_construction_never_fetches(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        ModelArkAssetLibrary(name="LIB")
        assert stub_fetches["groups"] == 0
        assert stub_fetches["library"] == 0

    def test_loading_a_saved_workflow_makes_no_network_call(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node.set_parameter_value("group_type", "Real people", initial_setup=True)
        node.set_parameter_value("status", "All", initial_setup=True)
        assert stub_fetches["groups"] == 0
        assert stub_fetches["library"] == 0
        assert node.get_parameter_value("group_type") == "Real people"

    @pytest.mark.parametrize("param_name,value", [("group_type", "Real people"), ("status", "All"), ("page", 2)])
    def test_filter_change_refetches(
        self, credentials: None, stub_fetches: dict[str, int], param_name: str, value: Any
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node.set_parameter_value(param_name, value)
        assert stub_fetches["library"] >= 1

    def test_group_change_refetches_library_only(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_groups([{"group_id": "g1", "name": "Group One", "group_type": "AIGC"}])
        before = stub_fetches["groups"]
        label = next(label for label in node._group_lookup if label.startswith("Group One"))
        node.set_parameter_value("group", label)
        assert stub_fetches["groups"] == before, "a group selection must not re-list groups"
        assert stub_fetches["library"] >= 1

    def test_name_change_makes_no_request(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node.set_parameter_value("name", "sunset")
        assert stub_fetches["library"] == 0

    def test_refresh_button_fetches_groups_and_library(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._on_refresh_clicked(None, None)  # type: ignore[arg-type]
        assert stub_fetches["groups"] == 1
        assert stub_fetches["library"] == 1


class TestAssetReconciliation:
    def test_default_selection_is_the_sentinel(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        assert node.get_parameter_value("asset") == asset_library_module._NO_ASSETS_LABEL
        assert node.get_parameter_value("asset_id") == ""

    def test_renamed_asset_is_matched_by_id_and_relabeled(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_library(_library_payload([_item("a1", "Alice")]))
        assert node.get_parameter_value("asset_id") == "a1"

        node._apply_fetched_library(_library_payload([_item("a1", "Alicia")]))
        assert node.get_parameter_value("asset_id") == "a1"
        assert "Alicia" in node.get_parameter_value("asset")

    def test_missing_asset_keeps_selection_and_badges_instead_of_resetting(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_library(_library_payload([_item("a1", "Alice")]))
        assert node.get_parameter_value("asset_id") == "a1"

        node._apply_fetched_library(_library_payload([_item("a2", "Bob")]))

        assert node.get_parameter_value("asset_id") == "a1", "a deleted-elsewhere asset must not silently swap"
        asset_param = node.get_parameter_by_name("asset")
        assert asset_param is not None
        badge = asset_param.get_badge()
        assert badge is not None
        assert "no longer exists" in badge.message

    def test_duplicate_names_get_disambiguated(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_library(_library_payload([_item("aaaaa1", "Portrait"), _item("bbbbb2", "Portrait")]))
        asset_param = node.get_parameter_by_name("asset")
        assert asset_param is not None
        choices = asset_param.find_elements_by_type(asset_library_module.Options)[0].choices
        labels = [c for c in choices if c.startswith("Portrait")]
        assert len(labels) == 2
        assert len(set(labels)) == 2


class TestOutputs:
    def test_output_is_empty_with_no_selection(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        ref, asset_id = node._build_outputs()
        assert ref is None
        assert asset_id == ""

    def test_output_reference_is_registered_and_byok(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_library(_library_payload([_item("a1", "Alice", asset_type="Video")]))

        ref, asset_id = node._build_outputs()
        assert asset_id == "a1"
        assert ref is not None
        assert get_provider_asset_byok(ref) is True
        assert get_registered_asset_id(ref) == "a1"
        assert get_provider_asset_kind(ref) == "Video"


class TestDeleteConfirmation:
    def test_first_click_arms_but_does_not_delete(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_library(_library_payload([_item("a1", "Alice")]))

        node._on_delete_clicked(None, None)  # type: ignore[arg-type]

        assert stub_fetches["delete"] == 0
        assert node._delete_armed is True
        assert "Alice" in node._delete_button.label
        assert node._delete_button.variant == "destructive"

    def test_second_click_while_armed_deletes(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_library(_library_payload([_item("a1", "Alice")]))

        node._on_delete_clicked(None, None)  # type: ignore[arg-type]
        node._on_delete_clicked(None, None)  # type: ignore[arg-type]

        assert stub_fetches["delete"] == 1
        assert node._delete_armed is False
        assert node._delete_button.label == asset_library_module._DELETE_BUTTON_LABEL

    def test_armed_state_disarms_on_selection_change(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_library(_library_payload([_item("a1", "Alice"), _item("a2", "Bob")]))

        node._on_delete_clicked(None, None)  # type: ignore[arg-type]
        assert node._delete_armed is True

        other_label = next(label for label in node._asset_lookup if label.startswith("Bob"))
        node.set_parameter_value("asset", other_label)

        assert node._delete_armed is False
        assert node._delete_button.label == asset_library_module._DELETE_BUTTON_LABEL
        assert stub_fetches["delete"] == 0

    def test_delete_with_no_selection_is_a_no_op(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._on_delete_clicked(None, None)  # type: ignore[arg-type]
        assert node._delete_armed is False
        assert stub_fetches["delete"] == 0

    def test_successful_delete_refreshes_and_clears_selection(
        self, credentials: None, stub_fetches: dict[str, int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_library(_library_payload([_item("a1", "Alice")]))

        def _library_after_delete(**_kwargs: Any) -> tuple[dict[str, Any], None]:
            stub_fetches["library"] += 1
            return _library_payload([]), None

        monkeypatch.setattr(asset_library_module, "fetch_modelark_library", _library_after_delete)

        node._on_delete_clicked(None, None)  # type: ignore[arg-type]
        node._on_delete_clicked(None, None)  # type: ignore[arg-type]

        assert stub_fetches["delete"] == 1
        assert node.get_parameter_value("asset_id") == ""
        ref, asset_id = node._build_outputs()
        assert ref is None
        assert asset_id == ""

    def test_failed_delete_keeps_selection_and_badges(
        self, credentials: None, stub_fetches: dict[str, int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_library(_library_payload([_item("a1", "Alice")]))

        monkeypatch.setattr(asset_library_module, "delete_modelark_asset", lambda _asset_id: "server says no")

        node._on_delete_clicked(None, None)  # type: ignore[arg-type]
        node._on_delete_clicked(None, None)  # type: ignore[arg-type]

        assert node.get_parameter_value("asset_id") == "a1"
        asset_param = node.get_parameter_by_name("asset")
        assert asset_param is not None
        badge = asset_param.get_badge()
        assert badge is not None
        assert "server says no" in badge.message

    def test_real_person_asset_shows_reverify_message_while_armed(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node.set_parameter_value("group_type", "Real people")
        node._apply_fetched_library(_library_payload([_item("a1", "Alice")]))

        node._on_delete_clicked(None, None)  # type: ignore[arg-type]

        message = node.get_message_by_name_or_element_id(asset_library_module._DELETE_REVERIFY_MESSAGE_NAME)
        assert message is not None
        assert message.authored_ui_options().get("hide") is not True

    def test_virtual_portrait_asset_never_shows_reverify_message(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_library(_library_payload([_item("a1", "Alice")]))

        node._on_delete_clicked(None, None)  # type: ignore[arg-type]

        message = node.get_message_by_name_or_element_id(asset_library_module._DELETE_REVERIFY_MESSAGE_NAME)
        assert message is not None
        assert message.authored_ui_options().get("hide") is True
