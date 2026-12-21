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


def _pick(node: ModelArkAssetLibrary, name: str) -> None:
    """Choose the already-fetched asset whose label starts with `name`, as a user would."""
    label = next(label for label in node._asset_lookup if label.startswith(name))
    node.set_parameter_value("asset", label)


def _fetch_and_pick(node: ModelArkAssetLibrary, items: list[dict[str, Any]], name: str) -> None:
    node._apply_fetched_library(_library_payload(items))
    _pick(node, name)


@pytest.fixture
def credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `_has_credentials()` report both secrets set, without touching real secrets."""
    monkeypatch.setattr(asset_library_module, "secrets_set", lambda _config: True)


@pytest.fixture
def stub_fetches(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Replace the network calls with counters so tests never touch the network."""
    calls = {"groups": 0, "library": 0, "delete": 0}

    def _groups(**_kwargs: Any) -> tuple[list[dict[str, Any]], None]:
        calls["groups"] += 1
        return [], None

    def _library(**_kwargs: Any) -> tuple[dict[str, Any], None]:
        calls["library"] += 1
        return _library_payload([]), None

    def _delete(_asset_id: str, **_kwargs: Any) -> None:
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
    def test_empty_state_points_at_the_refresh_button(self) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        assert node._page_message.value == "Click Refresh Assets to load your assets."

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

    def test_group_type_change_issues_exactly_one_groups_and_one_library_fetch(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        """`_update_option_choices` re-enters after_value_set("group"); that must not double-fetch."""
        node = ModelArkAssetLibrary(name="LIB")
        stub_fetches["groups"] = 0
        stub_fetches["library"] = 0

        node.set_parameter_value("group_type", "Real people")

        assert stub_fetches["groups"] == 1
        assert stub_fetches["library"] == 1

    def test_status_change_issues_exactly_one_library_fetch(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        stub_fetches["library"] = 0

        node.set_parameter_value("status", "All")

        assert stub_fetches["library"] == 1

    def test_group_change_refetches_library_only_exactly_once(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_groups([{"group_id": "g1", "name": "Group One", "group_type": "AIGC"}])
        before = stub_fetches["groups"]
        label = next(label for label in node._group_lookup if label.startswith("Group One"))
        stub_fetches["library"] = 0

        node.set_parameter_value("group", label)

        assert stub_fetches["groups"] == before, "a group selection must not re-list groups"
        assert stub_fetches["library"] == 1

    def test_name_change_makes_no_request(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node.set_parameter_value("name", "sunset")
        assert stub_fetches["library"] == 0

    def test_refresh_button_fetches_groups_and_library(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._on_refresh_clicked(None, None)  # type: ignore[arg-type]
        assert stub_fetches["groups"] == 1
        assert stub_fetches["library"] == 1


class TestPaging:
    @pytest.fixture
    def pages(self, monkeypatch: pytest.MonkeyPatch) -> list[int]:
        """Serve a 25-asset library at 10 per page and record each requested page."""
        requested: list[int] = []

        def _library(*, page: int, **_kwargs: Any) -> tuple[dict[str, Any], None]:
            requested.append(page)
            return {"items": [], "total": 25, "page": page, "page_size": 10}, None

        monkeypatch.setattr(asset_library_module, "fetch_modelark_library", _library)
        return requested

    @pytest.mark.parametrize(("param_name", "value"), [("status", "Failed"), ("group_type", "Real people")])
    def test_filter_change_goes_back_to_the_first_page(
        self, credentials: None, stub_fetches: dict[str, int], pages: list[int], param_name: str, value: str
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node.set_parameter_value("page", 3)
        pages.clear()

        node.set_parameter_value(param_name, value)

        assert node.get_parameter_value("page") == 1
        assert pages == [1]

    def test_page_past_the_end_moves_to_the_last_page(
        self, credentials: None, stub_fetches: dict[str, int], pages: list[int]
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        pages.clear()

        node.set_parameter_value("page", 5)

        assert node.get_parameter_value("page") == 3
        assert pages == [5, 3]

    def test_page_below_one_is_clamped(self, credentials: None, stub_fetches: dict[str, int], pages: list[int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        pages.clear()

        node.set_parameter_value("page", -1)

        assert node.get_parameter_value("page") == 1
        assert pages == [1]


class TestAssetReconciliation:
    def test_default_selection_is_the_sentinel(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        assert node.get_parameter_value("asset") == asset_library_module._NO_ASSETS_LABEL
        assert node.get_parameter_value("asset_id") == ""

    def test_renamed_asset_is_matched_by_id_and_relabeled(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        _fetch_and_pick(node, [_item("a1", "Alice")], "Alice")
        assert node.get_parameter_value("asset_id") == "a1"

        node._apply_fetched_library(_library_payload([_item("a1", "Alicia")]))
        assert node.get_parameter_value("asset_id") == "a1"
        assert "Alicia" in node.get_parameter_value("asset")

    def test_missing_asset_keeps_selection_and_badges_without_claiming_deletion(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        """A selection missing from this fetch may just be filtered or paginated out, not deleted."""
        node = ModelArkAssetLibrary(name="LIB")
        _fetch_and_pick(node, [_item("a1", "Alice")], "Alice")
        assert node.get_parameter_value("asset_id") == "a1"

        node._apply_fetched_library(_library_payload([_item("a2", "Bob")]))

        assert node.get_parameter_value("asset_id") == "a1", "a deleted-elsewhere asset must not silently swap"
        asset_param = node.get_parameter_by_name("asset")
        assert asset_param is not None
        badge = asset_param.get_badge()
        assert badge is not None
        assert "isn't in the current results" in badge.message
        assert "no longer exists" not in badge.message

    def test_missing_asset_sharing_a_label_keeps_both_selectable(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        _fetch_and_pick(node, [_item("a1", "Alice")], "Alice")
        stale_label = node.get_parameter_value("asset")

        # A different asset with the same label is on this page; the saved one is not.
        node._apply_fetched_library(_library_payload([_item("a2", "Alice")]))

        assert node._asset_lookup[stale_label] == ("a2", "Image")
        assert node.get_parameter_value("asset") == f"{stale_label} (a1)"
        assert node._asset_lookup[f"{stale_label} (a1)"] == ("a1", "Image")
        assert node.get_parameter_value("asset_id") == "a1"

        _click(node, [0])

        assert node.get_parameter_value("asset") == stale_label
        assert node.get_parameter_value("asset_id") == "a2"

    def test_missing_group_keeps_selection_and_badges_without_claiming_deletion(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        """Same rule for groups: a group missing from this (unpaginated) fetch isn't necessarily gone."""
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_groups([{"group_id": "g1", "name": "One", "group_type": "AIGC"}])
        label = next(lbl for lbl in node._group_lookup if lbl.startswith("One"))
        node.set_parameter_value("group", label)
        assert node.get_parameter_value("group_id") == "g1"

        node._apply_fetched_groups([{"group_id": "g2", "name": "Two", "group_type": "AIGC"}])

        group_param = node.get_parameter_by_name("group")
        assert group_param is not None
        badge = group_param.get_badge()
        assert badge is not None
        assert "isn't in the current results" in badge.message
        assert "no longer exists" not in badge.message

    def test_unrecognized_asset_type_is_excluded_and_badged(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        weird = _item("a2", "Weird")
        weird["asset_type"] = "Model3D"
        node._apply_fetched_library(_library_payload([_item("a1", "Alice"), weird]))

        asset_param = node.get_parameter_by_name("asset")
        assert asset_param is not None
        choices = asset_param.find_elements_by_type(asset_library_module.Options)[0].choices
        assert not any("Weird" in choice for choice in choices)
        badge = asset_param.get_badge()
        assert badge is not None
        assert "1 asset" in badge.message
        assert "unrecognized type" in badge.message

    def test_duplicate_names_get_disambiguated(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_library(_library_payload([_item("aaaaa1", "Portrait"), _item("bbbbb2", "Portrait")]))
        asset_param = node.get_parameter_by_name("asset")
        assert asset_param is not None
        choices = asset_param.find_elements_by_type(asset_library_module.Options)[0].choices
        labels = [c for c in choices if c.startswith("Portrait")]
        assert len(labels) == 2
        assert len(set(labels)) == 2


class TestStaleLookupAfterReopen:
    """A fresh instance's lookup knows only the sentinel until a fetch repopulates it.

    Picking a label the lookup cannot resolve must never keep whatever id happened to be saved;
    that id may belong to a completely different label from before the workflow was reopened.
    """

    def test_picking_an_unresolvable_asset_label_clears_the_old_id(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        # Simulate the engine replaying a saved workflow: both values arrive together via
        # initial_setup=True, which skips after_value_set entirely, exactly as on a real reopen.
        node.set_parameter_value("asset", "Alice · Image · Active", initial_setup=True)
        node.set_parameter_value("asset_id", "a1", initial_setup=True)
        node.set_parameter_value("asset_kind", "Image", initial_setup=True)

        # The user picks a different, also-unresolvable label before any refresh.
        node.set_parameter_value("asset", "Bob · Image · Active")

        assert node.get_parameter_value("asset_id") == "", "the old id must not survive an unresolvable pick"
        ref, asset_id = node._build_outputs()
        assert ref is None
        assert asset_id == ""

    def test_picking_an_unresolvable_group_label_clears_the_old_id(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node.set_parameter_value("group", "Alice's Group", initial_setup=True)
        node.set_parameter_value("group_id", "g1", initial_setup=True)

        node.set_parameter_value("group", "Someone Else's Group")

        assert node.get_parameter_value("group_id") == "", "the old group id must not survive an unresolvable pick"

    def test_repicking_the_unchanged_label_keeps_the_id(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        """A set that doesn't actually change the label must not look like an unresolvable pick."""
        node = ModelArkAssetLibrary(name="LIB")
        # A saved workflow restores the dropdown's choices along with its value.
        asset_param = node.get_parameter_by_name("asset")
        assert asset_param is not None
        asset_param.find_elements_by_type(asset_library_module.Options)[0].choices = [
            asset_library_module._NO_ASSETS_LABEL,
            "Alice · Image · Active",
        ]
        node.set_parameter_value("asset", "Alice · Image · Active", initial_setup=True)
        node.set_parameter_value("asset_id", "a1", initial_setup=True)
        node.set_parameter_value("asset_kind", "Image", initial_setup=True)

        node.set_parameter_value("asset", "Alice · Image · Active")

        assert node.get_parameter_value("asset_id") == "a1"


class TestOutputs:
    def test_output_is_empty_with_no_selection(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        ref, asset_id = node._build_outputs()
        assert ref is None
        assert asset_id == ""

    def test_output_reference_is_registered_and_byok(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        _fetch_and_pick(node, [_item("a1", "Alice", asset_type="Video")], "Alice")

        ref, asset_id = node._build_outputs()
        assert asset_id == "a1"
        assert ref is not None
        assert get_provider_asset_byok(ref) is True
        assert get_registered_asset_id(ref) == "a1"
        assert get_provider_asset_kind(ref) == "Video"


class TestDeleteConfirmation:
    def test_first_click_arms_but_does_not_delete(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        _fetch_and_pick(node, [_item("a1", "Alice")], "Alice")

        node._on_delete_clicked(None, None)  # type: ignore[arg-type]

        assert stub_fetches["delete"] == 0
        assert node._delete_armed is True
        assert "Alice" in node._delete_button.label
        assert node._delete_button.variant == "destructive"

    def test_second_click_while_armed_deletes(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        _fetch_and_pick(node, [_item("a1", "Alice")], "Alice")

        node._on_delete_clicked(None, None)  # type: ignore[arg-type]
        node._on_delete_clicked(None, None)  # type: ignore[arg-type]

        assert stub_fetches["delete"] == 1
        assert node._delete_armed is False
        assert node._delete_button.label == asset_library_module._DELETE_BUTTON_LABEL

    def test_armed_state_disarms_on_selection_change(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        _fetch_and_pick(node, [_item("a1", "Alice"), _item("a2", "Bob")], "Alice")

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
        _fetch_and_pick(node, [_item("a1", "Alice")], "Alice")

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
        _fetch_and_pick(node, [_item("a1", "Alice")], "Alice")

        monkeypatch.setattr(
            asset_library_module, "delete_modelark_asset", lambda _asset_id, **_kwargs: "server says no"
        )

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
        _fetch_and_pick(node, [_item("a1", "Alice")], "Alice")

        node._on_delete_clicked(None, None)  # type: ignore[arg-type]

        message = node.get_message_by_name_or_element_id(asset_library_module._DELETE_REVERIFY_MESSAGE_NAME)
        assert message is not None
        assert message.authored_ui_options().get("hide") is not True

    def test_virtual_portrait_asset_never_shows_reverify_message(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        _fetch_and_pick(node, [_item("a1", "Alice")], "Alice")

        node._on_delete_clicked(None, None)  # type: ignore[arg-type]

        message = node.get_message_by_name_or_element_id(asset_library_module._DELETE_REVERIFY_MESSAGE_NAME)
        assert message is not None
        assert message.authored_ui_options().get("hide") is True


def _gallery(node: ModelArkAssetLibrary) -> dict[str, Any]:
    return node.get_parameter_value("gallery")


class TestGallery:
    def test_gallery_is_empty_before_any_fetch(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        assert _gallery(node)["items"] == []

    def test_gallery_is_never_saved(self) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        gallery_param = node.get_parameter_by_name("gallery")
        assert gallery_param is not None
        assert gallery_param.serializable is False

    def test_fetch_shows_one_labelled_cell_per_asset(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_library(
            _library_payload(
                [
                    _item("a1", "Alice"),
                    _item("v1", "Clip", asset_type="Video", status="Processing"),
                    _item("s1", "Voice", asset_type="Audio"),
                ]
            )
        )

        assert _gallery(node)["items"] == [
            {"type": "image", "url": "https://example.com/a1", "label": "Alice · Active"},
            {"type": "video", "url": "https://example.com/v1", "label": "Clip · Processing"},
            {"type": "audio", "url": "https://example.com/s1", "label": "Voice · Active"},
        ]
        assert _gallery(node)["selected_indices"] == []

    def test_asset_without_a_preview_gets_a_text_card(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        clip = _item("v1", "Clip", asset_type="Video")
        clip["preview_url"] = None
        node._apply_fetched_library(_library_payload([clip]))

        assert _gallery(node)["items"] == [{"type": "text", "value": "Video · no preview", "label": "Clip · Active"}]

    def test_unrecognized_type_is_left_out_like_the_dropdown(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        weird = _item("w1", "Weird", asset_type="Model3D")
        node._apply_fetched_library(_library_payload([weird, _item("a1", "Alice")]))

        assert [cell["label"] for cell in _gallery(node)["items"]] == ["Alice · Active"]

    def test_picking_an_asset_highlights_its_cell(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        _fetch_and_pick(node, [_item("a1", "Alice"), _item("a2", "Bob")], "Bob")

        assert _gallery(node)["selected_indices"] == [1]

    def test_filter_change_replaces_the_gallery_with_the_new_page(
        self, credentials: None, stub_fetches: dict[str, int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_library(_library_payload([_item("a1", "Alice")]))

        monkeypatch.setattr(
            asset_library_module,
            "fetch_modelark_library",
            lambda **_kwargs: (_library_payload([_item("a2", "Bob", status="Failed")]), None),
        )
        node.set_parameter_value("status", "All")

        assert [cell["label"] for cell in _gallery(node)["items"]] == ["Bob · Failed"]

    def test_failed_fetch_keeps_the_gallery_matching_the_dropdown(
        self, credentials: None, stub_fetches: dict[str, int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_library(_library_payload([_item("a1", "Alice")]))

        monkeypatch.setattr(asset_library_module, "fetch_modelark_library", lambda **_kwargs: (None, "boom"))
        node.set_parameter_value("page", 2)

        assert [cell["label"] for cell in _gallery(node)["items"]] == ["Alice · Active"]
        asset_param = node.get_parameter_by_name("asset")
        assert asset_param is not None
        badge = asset_param.get_badge()
        assert badge is not None
        assert "boom" in badge.message

    def test_delete_drops_the_asset_even_when_the_refresh_fails(
        self, credentials: None, stub_fetches: dict[str, int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        _fetch_and_pick(node, [_item("a1", "Alice"), _item("a2", "Bob")], "Alice")

        monkeypatch.setattr(asset_library_module, "fetch_modelark_library", lambda **_kwargs: (None, "boom"))
        node._on_delete_clicked(None, None)  # type: ignore[arg-type]
        node._on_delete_clicked(None, None)  # type: ignore[arg-type]

        assert [cell["label"] for cell in _gallery(node)["items"]] == ["Bob · Active"]
        assert _gallery(node)["selected_indices"] == []

    def test_layout_the_user_chose_survives_a_fetch(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node.set_parameter_value("gallery", {**_gallery(node), "columns": 2, "layout": "masonry"})

        node._apply_fetched_library(_library_payload([_item("a1", "Alice")]))

        assert _gallery(node)["columns"] == 2
        assert _gallery(node)["layout"] == "masonry"


def _click(node: ModelArkAssetLibrary, indices: list[int]) -> None:
    """What the SelectFromGrid widget sends when a thumbnail is clicked."""
    node.set_parameter_value("gallery", {**_gallery(node), "selected_indices": indices})


class TestGallerySelection:
    def test_clicking_a_thumbnail_selects_that_asset(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_library(_library_payload([_item("a1", "Alice"), _item("v1", "Clip", asset_type="Video")]))

        _click(node, [1])

        assert node.get_parameter_value("asset").startswith("Clip")
        assert node.get_parameter_value("asset_id") == "v1"
        ref, asset_id = node._build_outputs()
        assert asset_id == "v1"
        assert get_provider_asset_kind(ref) == "Video"
        assert _gallery(node)["selected_indices"] == [1]

    def test_clicking_a_thumbnail_disarms_delete(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        _fetch_and_pick(node, [_item("a1", "Alice"), _item("a2", "Bob")], "Alice")
        node._on_delete_clicked(None, None)  # type: ignore[arg-type]
        assert node._delete_armed is True

        _click(node, [1])

        assert node._delete_armed is False
        assert node.get_parameter_value("asset_id") == "a2"
        assert stub_fetches["delete"] == 0

    def test_clicking_the_selected_thumbnail_keeps_the_selection(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        _fetch_and_pick(node, [_item("a1", "Alice"), _item("a2", "Bob")], "Bob")

        _click(node, [])

        assert node.get_parameter_value("asset_id") == "a2"
        assert _gallery(node)["selected_indices"] == [1]

    def test_clicking_skips_unrecognized_types_when_indexing(
        self, credentials: None, stub_fetches: dict[str, int]
    ) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        weird = _item("w1", "Weird", asset_type="Model3D")
        node._apply_fetched_library(_library_payload([weird, _item("a1", "Alice")]))

        _click(node, [0])

        assert node.get_parameter_value("asset_id") == "a1"

    def test_clicking_never_fetches(self, credentials: None, stub_fetches: dict[str, int]) -> None:
        node = ModelArkAssetLibrary(name="LIB")
        node._apply_fetched_library(_library_payload([_item("a1", "Alice")]))
        stub_fetches["library"] = 0

        _click(node, [0])

        assert stub_fetches["library"] == 0
