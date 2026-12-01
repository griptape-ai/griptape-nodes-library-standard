"""Tests for the Display node picking a widget from what is connected."""

import asyncio
from unittest.mock import patch

from griptape.artifacts import ImageUrlArtifact

from griptape_nodes_library.misc.display import Display


def _resolve_to_localhost(self: object, path: str) -> str:  # noqa: ARG001
    return f"http://localhost/{path}"


class TestDisplay:
    def test_image_value_shows_image_viewer(self) -> None:
        node = Display(name="d")
        node.set_parameter_value("value", ImageUrlArtifact("http://x/a.png"))
        assert node.pass_thru_parameter.ui_options["display"] == "image"
        assert node.grid_param.hide is True

    def test_declared_video_type_shows_video_before_value(self) -> None:
        node = Display(name="d")
        node.pass_thru_parameter.type = "VideoUrlArtifact"
        node._apply_display(node.get_parameter_value("value"))
        assert node.pass_thru_parameter.ui_options["display"] == "video"

    def test_list_shows_grid_and_keeps_ports(self) -> None:
        node = Display(name="d")
        with patch.object(Display, "_resolve_url_string", _resolve_to_localhost):
            node.set_parameter_value("value", ["hello", {"a": 1}, "b.png"])
        grid = node.get_parameter_value("grid")
        assert [i["type"] for i in grid["items"]] == ["text", "dict", "image"]
        assert node.grid_param.hide is False
        assert node.pass_thru_parameter.hide_property is True
        assert node.pass_thru_parameter.hide is False

    def test_list_then_text_switches_back(self) -> None:
        node = Display(name="d")
        node.set_parameter_value("value", ["a"])
        node.set_parameter_value("value", "plain")
        assert node.grid_param.hide is True
        assert node.pass_thru_parameter.hide_property is False

    def test_list_passes_through_unchanged(self) -> None:
        node = Display(name="d")
        items = ["a", "b"]
        node.set_parameter_value("value", items)
        asyncio.run(node.aprocess())
        assert node.parameter_output_values["value"] == items

    def test_grid_is_display_only_and_stays_so_after_a_list_update(self) -> None:
        node = Display(name="d")
        node.set_parameter_value("value", ["a"])
        node.set_parameter_value("value", ["a", "b"])
        assert node.get_parameter_value("grid")["settings"]["selectable"] is False

    def test_list_grid_defaults_to_masonry(self) -> None:
        node = Display(name="d")
        node.set_parameter_value("value", ["a"])
        assert node.get_parameter_value("grid")["layout"] == "masonry"

    def test_empty_and_unconnected_show_placeholder(self) -> None:
        node = Display(name="d")
        node._apply_display(node.get_parameter_value("value"))
        assert node.pass_thru_parameter.ui_options["placeholder_text"]
        node.set_parameter_value("value", "")
        assert node.pass_thru_parameter.ui_options["placeholder_text"]

    def test_custom_type_is_shown_in_json_view_and_value_keeps_its_type(self) -> None:
        node = Display(name="d")
        param = node.pass_thru_parameter
        param.type = "Agent"
        param.output_type = "Agent"
        wire = {"model": "x"}
        node.set_parameter_value("value", wire)
        # The engine reads `type` as the value's type, so it must stay what the source declared.
        assert param.type == "Agent"
        assert param.output_type == "Agent"
        assert node.get_parameter_value("value") is wire
        assert node.get_parameter_value("json_view") == wire
        assert node.json_param.hide is False
        assert param.hide_property is True
        assert param.hide is False

    def test_json_view_copes_with_values_json_cannot_hold(self) -> None:
        node = Display(name="d")
        node.pass_thru_parameter.type = "Tool"
        node.set_parameter_value("value", {"obj": object})
        assert isinstance(node.get_parameter_value("json_view")["obj"], str)

    def test_plain_types_hide_json_view(self) -> None:
        node = Display(name="d")
        node.set_parameter_value("value", "plain")
        assert node.json_param.hide is True
        assert node.pass_thru_parameter.hide_property is False

    def test_custom_type_without_value_shows_json_view(self) -> None:
        node = Display(name="d")
        node.pass_thru_parameter.type = "Agent"
        node._apply_display(node.get_parameter_value("value"))
        assert node.pass_thru_parameter.type == "Agent"
        assert node.json_param.hide is False

    def test_number_type_keeps_its_own_widget(self) -> None:
        node = Display(name="d")
        node.pass_thru_parameter.type = "float"
        node.set_parameter_value("value", 1.5)
        assert node.pass_thru_parameter.type == "float"

    def test_known_media_types_keep_their_own_widget(self) -> None:
        expected = {
            "ImageUrlArtifact": "image",
            "VideoUrlArtifact": "video",
            "AudioUrlArtifact": "audio",
            "ThreeDUrlArtifact": "3d",
            "GLTFUrlArtifact": "3d",
        }
        for type_name, display in expected.items():
            node = Display(name="d")
            node.pass_thru_parameter.type = type_name
            node._apply_display(node.get_parameter_value("value"))
            assert node.pass_thru_parameter.type == type_name
            assert node.pass_thru_parameter.ui_options["display"] == display

    def test_list_grid_leaves_the_layout_to_the_widget(self) -> None:
        node = Display(name="d")
        node.set_parameter_value("value", ["a"])
        # The widget's Grid, Masonry and List toggle writes "layout" back, and a list update must keep it.
        node.set_parameter_value("grid", {**node.get_parameter_value("grid"), "layout": "list"})
        node.set_parameter_value("value", ["a", "b"])
        assert node.get_parameter_value("grid")["layout"] == "list"

    def test_a_list_restored_on_workflow_load_fills_the_grid(self) -> None:
        node = Display(name="d")
        # A workflow load sets values with initial_setup, which skips after_value_set.
        node.set_parameter_value("value", ["a", "b"], initial_setup=True)
        assert len(node.get_parameter_value("grid")["items"]) == 2
        assert node.grid_param.hide is False
        assert node.pass_thru_parameter.hide_property is True

    def test_a_custom_type_restored_on_workflow_load_fills_the_json_view(self) -> None:
        node = Display(name="d")
        node.pass_thru_parameter.type = "Agent"
        node.set_parameter_value("value", {"model": "x"}, initial_setup=True)
        assert node.get_parameter_value("json_view") == {"model": "x"}
        assert node.json_param.hide is False

    def test_media_restored_on_workflow_load_gets_its_viewer(self) -> None:
        node = Display(name="d")
        node.set_parameter_value("value", ImageUrlArtifact("http://x/a.png"), initial_setup=True)
        assert node.pass_thru_parameter.ui_options["display"] == "image"

    def test_all_typed_source_is_judged_by_its_value(self) -> None:
        # Get From List, Get Dict Value, Select From Grid and others declare "all".
        image = Display(name="d")
        image.pass_thru_parameter.type = "all"
        image.set_parameter_value("value", ImageUrlArtifact("http://x/a.png"))
        assert image.pass_thru_parameter.ui_options["display"] == "image"
        assert image.pass_thru_parameter.hide_property is False
        assert image.json_param.hide is True

        text = Display(name="d")
        text.pass_thru_parameter.type = "all"
        text.set_parameter_value("value", "hello")
        assert text.pass_thru_parameter.ui_options["multiline"] is True
        assert text.json_param.hide is True

        items = Display(name="d")
        items.pass_thru_parameter.type = "all"
        items.set_parameter_value("value", ["a", "b"])
        assert items.grid_param.hide is False
        assert len(items.get_parameter_value("grid")["items"]) == 2

    def test_nested_lists_are_flattened_by_default_and_the_output_stays_nested(self) -> None:
        node = Display(name="d")
        nested = [["a", "b"], ["c", ["d", "e"]], "f"]
        node.set_parameter_value("value", nested)
        grid = node.get_parameter_value("grid")
        assert [item["value"] for item in grid["items"]] == ["a", "b", "c", "d", "e", "f"]
        assert grid["settings"]["can_flatten"] is True
        assert node.get_parameter_value("value") == nested

    def test_unflattened_nested_list_is_one_compact_card_with_paths_for_artifacts(self) -> None:
        node = Display(name="d")
        node.set_parameter_value("value", [[ImageUrlArtifact("x.png"), "b"], "c"])
        node.set_parameter_value("grid", {**node.get_parameter_value("grid"), "flatten": False})
        items = node.get_parameter_value("grid")["items"]
        assert [item["value"] for item in items] == ['["x.png", "b"]', "c"]

    def test_flatten_toggle_from_the_widget_rebuilds_the_grid_once(self) -> None:
        node = Display(name="d")
        node.set_parameter_value("value", [["a", "b"], "c"])
        assert len(node.get_parameter_value("grid")["items"]) == 3
        node.set_parameter_value("grid", {**node.get_parameter_value("grid"), "flatten": False})
        assert len(node.get_parameter_value("grid")["items"]) == 2
        node.set_parameter_value("grid", {**node.get_parameter_value("grid"), "flatten": True})
        assert len(node.get_parameter_value("grid")["items"]) == 3

    def test_flat_list_offers_no_flatten_checkbox(self) -> None:
        node = Display(name="d")
        node.set_parameter_value("value", ["a", "b"])
        assert node.get_parameter_value("grid")["settings"]["can_flatten"] is False
