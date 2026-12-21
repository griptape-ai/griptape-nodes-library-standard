"""Tests for the Display node picking a widget from what is connected."""

import asyncio
from unittest.mock import patch

import pytest
from griptape.artifacts import ImageUrlArtifact
from griptape_nodes.files.file import FileLoadError
from griptape_nodes.retained_mode.events.os_events import FileIOFailureReason
from PIL import Image

from griptape_nodes_library.misc.display import (
    _CODE_METRICS,
    _TEXT_METRICS,
    Display,
    compute_media_node_size,
    compute_text_node_height,
)
from griptape_nodes_library.splat.splat_artifact import SplatUrlArtifact
from griptape_nodes_library.three_d.three_d_artifact import ThreeDUrlArtifact
from griptape_nodes_library.utils.preview_kind import PreviewKind, ProviderFormat, preview_kind


def _resolve_to_localhost(self: object, path: str) -> str:  # noqa: ARG001
    return f"http://localhost/{path}"


# Kept before the autouse fixture below replaces it on the class.
_REAL_MEDIA_SIZE = Display._media_size


@pytest.fixture(autouse=True)
def _no_media_probe():
    """The tests use fake URLs, so don't try to read or probe them."""
    with patch.object(Display, "_media_size", return_value=None):
        yield


@pytest.fixture
def requests():
    """Capture the metadata requests a node sends instead of reaching for an engine."""
    with patch("griptape_nodes_library.misc.display.GriptapeNodes.handle_request") as handle:
        yield handle


class TestDisplay:
    def test_image_value_shows_image_viewer(self) -> None:
        node = Display(name="d")
        node.set_parameter_value("value", ImageUrlArtifact("http://x/a.png"))
        assert node.preview_param.ui_options["display"] == "image"
        assert node.preview_param.type == "ImageUrlArtifact"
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

    @pytest.mark.parametrize(("type_name", "paths"), [("json", ["a.png", "b.png"]), ("Sequence", ["a.mp4", "b.mp4"])])
    def test_a_list_of_media_paths_shown_outside_the_grid_runs(self, type_name, paths) -> None:
        node = Display(name="d")
        node.pass_thru_parameter.type = type_name
        node.set_parameter_value("value", paths)
        with patch.object(Display, "_resolve_url_string", _resolve_to_localhost):
            asyncio.run(node.aprocess())
        assert node.grid_param.hide is True
        assert node.parameter_output_values["value"] == paths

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
        assert node.preview_param.hide is False
        assert node.preview_param.ui_options["display"] == "image"

    def test_all_typed_source_is_judged_by_its_value(self) -> None:
        # Get From List, Get Dict Value, Select From Grid and others declare "all".
        image = Display(name="d")
        image.pass_thru_parameter.type = "all"
        image.set_parameter_value("value", ImageUrlArtifact("http://x/a.png"))
        # The wire keeps its type, so the viewer lives on the preview parameter and the value's own widget hides.
        assert image.preview_param.ui_options["display"] == "image"
        assert image.preview_param.hide is False
        assert image.pass_thru_parameter.type == "all"
        assert image.pass_thru_parameter.hide_property is True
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

    def test_node_size_matches_the_editors_drop_formula(self) -> None:
        # Values worked out from computeMediaNodeSize in the editor.
        assert compute_media_node_size(800, 600) == {"width": 800, "height": 600 + 280}
        assert compute_media_node_size(4000, 2000) == {"width": 1024, "height": 512 + 280}
        assert compute_media_node_size(100, 100) == {"width": 600, "height": 520 + 280}
        assert compute_media_node_size(2000, 100) == {"width": 1024, "height": 51 + 280}

    def test_a_new_image_sizes_the_node_once_with_display_chrome(self, requests) -> None:
        node = Display(name="d")
        with patch.object(Display, "_media_size", return_value=(800, 600)):
            node.set_parameter_value("value", ImageUrlArtifact("http://x/a.png"))
        request = requests.call_args.args[0]
        # 600 of picture and the 232 Display needs around it, not the 280 a Load node needs.
        assert request.metadata["size"] == {"width": 800, "height": 832}
        assert request.metadata["display_fit"]["url"] == "http://x/a.png"

    def test_the_same_media_is_not_measured_again_on_a_rerun(self, requests) -> None:
        node = Display(name="d", metadata={"display_fit": {"width": 800, "height": 600, "url": "http://x/a.png"}})
        with patch.object(Display, "_media_size") as measure:
            node.set_parameter_value("value", ImageUrlArtifact("http://x/a.png"))
        measure.assert_not_called()
        requests.assert_not_called()

    def test_different_media_of_the_same_size_is_remembered_but_keeps_the_node_size(self, requests) -> None:
        node = Display(name="d", metadata={"display_fit": {"width": 800, "height": 600, "url": "http://x/a.png"}})
        with patch.object(Display, "_media_size", return_value=(800, 600)):
            node.set_parameter_value("value", ImageUrlArtifact("http://x/b.png"))
        metadata = requests.call_args.args[0].metadata
        assert "size" not in metadata
        assert metadata["display_fit"]["url"] == "http://x/b.png"

    def test_media_of_a_different_size_resizes_the_node(self, requests) -> None:
        node = Display(name="d", metadata={"display_fit": {"width": 800, "height": 600, "url": "http://x/a.png"}})
        with patch.object(Display, "_media_size", return_value=(1024, 512)):
            node.set_parameter_value("value", ImageUrlArtifact("http://x/b.png"))
        assert requests.call_args.args[0].metadata["size"] == compute_media_node_size(1024, 512, 232)

    def test_loading_a_workflow_does_not_resize_the_node(self, requests) -> None:
        node = Display(name="d")
        with patch.object(Display, "_media_size", return_value=(800, 600)):
            node.set_parameter_value("value", ImageUrlArtifact("http://x/a.png"), initial_setup=True)
        node.set_parameter_value("value", "some text", initial_setup=True)
        requests.assert_not_called()

    def test_a_3d_model_gets_an_800_by_600_viewer(self, requests) -> None:
        node = Display(name="d")
        node.set_parameter_value("value", ThreeDUrlArtifact("http://x/model.glb"))
        assert requests.call_args.args[0].metadata["size"] == compute_media_node_size(800, 600, 232)

    def test_text_height_follows_the_wrapped_line_count(self) -> None:
        assert compute_text_node_height("short", 600) == 240
        one_line_chars = (600 - 96) // 8
        two_lines = "x" * (one_line_chars + 1)
        assert compute_text_node_height(two_lines, 600) == 240
        assert compute_text_node_height("\n".join(["line"] * 15), 600) == 15 * _TEXT_METRICS[0] + _TEXT_METRICS[3]
        assert compute_text_node_height("\n".join(["line"] * 500), 600) == 900

    def test_new_text_resizes_the_node_but_the_same_height_does_not(self, requests) -> None:
        node = Display(name="d")
        node.set_parameter_value("value", "\n".join(["line"] * 15))
        request = requests.call_args.args[0]
        assert request.metadata["size"] == {"width": 600, "height": 15 * _TEXT_METRICS[0] + _TEXT_METRICS[3]}
        node.metadata["display_fit"] = request.metadata["display_fit"]
        requests.reset_mock()
        node.set_parameter_value("value", "\n".join(["other"] * 15))
        requests.assert_not_called()
        node.set_parameter_value("value", "one line")
        assert requests.call_args.args[0].metadata["size"]["height"] == 240

    def test_text_keeps_a_width_the_node_already_has(self, requests) -> None:
        node = Display(name="d", metadata={"size": {"width": 900, "height": 400}})
        node.set_parameter_value("value", "\n".join(["line"] * 20))
        assert requests.call_args.args[0].metadata["size"]["width"] == 900

    def test_values_with_no_size_to_fit_leave_the_node_alone(self, requests) -> None:
        node = Display(name="d")
        for value in (3, True, None, "   ", ["a", "b"]):
            node.set_parameter_value("value", value)
        requests.assert_not_called()

    def test_a_3d_model_that_arrives_as_a_dict_still_gets_the_viewer_size(self, requests) -> None:
        # Load 3D's output reaches the node as the dict an artifact travels as, which once sized as JSON text.
        node = Display(name="d")
        node.pass_thru_parameter.type = "ThreeDUrlArtifact"
        node.set_parameter_value("value", {"type": "ThreeDUrlArtifact", "value": "http://x/model.glb"})
        assert requests.call_args.args[0].metadata["size"] == compute_media_node_size(800, 600, 232)

    def test_an_image_that_arrives_as_a_dict_is_measured_from_its_url(self, tmp_path) -> None:
        Image.new("RGB", (800, 600)).save(tmp_path / "a.png")
        node = Display(name="d")
        value = {"type": "ImageUrlArtifact", "value": str(tmp_path / "a.png")}
        assert _REAL_MEDIA_SIZE(node, value, "image") == (800, 600)

    @pytest.mark.parametrize("kind", ["image", "video"])
    def test_media_on_another_host_is_not_downloaded_to_be_measured(self, kind) -> None:
        node = Display(name="d")
        with (
            patch("griptape_nodes_library.misc.display.get_image_dimensions_from_artifact") as image,
            patch("griptape_nodes_library.misc.display.extract_video_metadata_structured") as video,
        ):
            assert _REAL_MEDIA_SIZE(node, ImageUrlArtifact("https://example.com/a"), kind) is None
        image.assert_not_called()
        video.assert_not_called()

    @pytest.mark.parametrize(
        "error",
        [
            FileLoadError(FileIOFailureReason.INVALID_PATH, "no project"),
            RuntimeError("FFmpeg/FFprobe not found"),
        ],
    )
    def test_a_video_that_cannot_be_measured_leaves_the_size_alone(self, tmp_path, error) -> None:
        node = Display(name="d")
        with patch("griptape_nodes_library.misc.display.extract_video_metadata_structured", side_effect=error):
            assert (
                _REAL_MEDIA_SIZE(node, {"type": "VideoUrlArtifact", "value": str(tmp_path / "a.mp4")}, "video") is None
            )

    def test_yaml_xml_html_and_python_keep_the_editors_own_widget(self) -> None:
        for type_name in ("yaml", "xml", "html", "python", "json"):
            node = Display(name="d")
            node.pass_thru_parameter.type = type_name
            node.set_parameter_value("value", "a: 1")
            assert node.json_param.hide is True, type_name
            assert node.pass_thru_parameter.hide_property is False, type_name

    def test_yaml_text_sizes_the_node_by_its_lines(self, requests) -> None:
        node = Display(name="d")
        node.pass_thru_parameter.type = "yaml"
        node.set_parameter_value("value", "\n".join(f"key{i}: {i}" for i in range(15)))
        assert requests.call_args.args[0].metadata["size"] == {
            "width": 600,
            "height": 15 * _CODE_METRICS[0] + _CODE_METRICS[3],
        }

    def test_json_dict_sizes_the_node_by_its_formatted_lines(self, requests) -> None:
        node = Display(name="d")
        node.pass_thru_parameter.type = "json"
        node.set_parameter_value("value", {f"k{i}": i for i in range(12)})
        # indent=2 puts each key on its own line, plus the braces.
        assert requests.call_args.args[0].metadata["size"]["height"] == 14 * _CODE_METRICS[0] + _CODE_METRICS[3]

    def test_a_viewer_that_is_not_text_is_never_sized_as_text(self, requests) -> None:
        node = Display(name="d")
        node.pass_thru_parameter.type = "AudioUrlArtifact"
        node.set_parameter_value("value", {"type": "AudioUrlArtifact", "value": "http://x/a.mp3"})
        requests.assert_not_called()

    def test_a_long_yaml_document_stops_growing_at_the_cap(self, requests) -> None:
        node = Display(name="d")
        node.pass_thru_parameter.type = "yaml"
        node.set_parameter_value("value", "\n".join(f"key{i}: {i}" for i in range(500)))
        assert requests.call_args.args[0].metadata["size"]["height"] == 900

    def test_a_type_we_do_not_know_leaves_the_node_size_alone(self, requests) -> None:
        node = Display(name="d")
        node.pass_thru_parameter.type = "Agent"
        node.set_parameter_value("value", {"model": "x"})
        node.set_parameter_value("value", "some text on an unknown type")
        requests.assert_not_called()

    def test_yaml_height_matches_a_measured_node(self) -> None:
        # Measured on a rendered Display: 5 lines of yaml showed 94px of editor in a 300px node, so about 206px of
        # chrome around the editor. 5 lines at 20px plus the 220px we allow leaves a line's worth of slack.
        assert compute_text_node_height("one: two\nthree: |\n  - foo\n  - bar\n  - humbug", 600, code=True) == 320

    def test_a_yaml_document_never_ends_up_shorter_than_its_lines(self) -> None:
        for count in (1, 5, 12, 25, 40):
            text = "\n".join(f"key{i}: value" for i in range(count))
            height = compute_text_node_height(text, 600, code=True)
            visible_lines = (height - 206) // 20
            assert visible_lines >= min(count, (900 - 206) // 20), count


class TestPreviewKinds:
    @pytest.mark.parametrize(
        ("value", "type_name", "display"),
        [
            (ImageUrlArtifact("http://x/a.exr"), "ImageUrlArtifact", "image"),
            (ThreeDUrlArtifact("http://x/a.glb"), "ThreeDUrlArtifact", "3d"),
            (SplatUrlArtifact("http://x/a.spz"), "SplatUrlArtifact", None),
            ({"type": "VideoUrlArtifact", "value": "http://x/a.mp4"}, "VideoUrlArtifact", "video"),
            ({"type": "AudioUrlArtifact", "value": "http://x/a.wav"}, "AudioUrlArtifact", "audio"),
        ],
    )
    def test_undeclared_wire_gets_a_preview_of_the_values_type(self, value, type_name, display) -> None:
        node = Display(name="d")
        node.pass_thru_parameter.type = "all"
        node.set_parameter_value("value", value)
        assert node.preview_param.hide is False
        assert node.preview_param.type == type_name
        assert node.preview_param.ui_options.get("display") == display
        assert node.pass_thru_parameter.type == "all"

    @pytest.mark.parametrize(
        ("path", "kind"),
        [
            ("/a/model.glb", PreviewKind.THREE_D),
            ("model.GLTF", PreviewKind.THREE_D),
            ("world.spz", PreviewKind.SPLAT),
            ("notes.txt", None),
        ],
    )
    def test_path_extension_picks_the_kind(self, path, kind) -> None:
        assert preview_kind(path) == kind

    def test_plain_dict_and_text_get_no_preview(self) -> None:
        for value in ({"a": 1}, "photo.png", None):
            node = Display(name="d")
            node.pass_thru_parameter.type = "all"
            node.set_parameter_value("value", value)
            assert node.preview_param.hide is True

    def test_preview_hides_again_when_the_value_is_text(self) -> None:
        node = Display(name="d")
        node.pass_thru_parameter.type = "all"
        node.set_parameter_value("value", ImageUrlArtifact("http://x/a.png"))
        node.set_parameter_value("value", "plain")
        assert node.preview_param.hide is True
        assert node.pass_thru_parameter.hide_property is False

    def test_splat_in_a_list_is_named_not_printed(self) -> None:
        node = Display(name="d")
        node.set_parameter_value("value", [SplatUrlArtifact("http://x/world.spz"), ThreeDUrlArtifact("http://x/m.glb")])
        values = [item["value"] for item in node.get_parameter_value("grid")["items"]]
        assert values == ["world.spz", "m.glb"]

    def test_exr_in_a_list_is_text_until_a_provider_previews_it(self) -> None:
        provider = ProviderFormat("EXR", PreviewKind.IMAGE)
        with (
            patch("griptape_nodes_library.lists.grid_items.provider_for_path", return_value=provider),
            patch("griptape_nodes_library.utils.preview_kind.provider_for_path", return_value=provider),
        ):
            node = Display(name="d")
            node.set_parameter_value("value", [ImageUrlArtifact("/tmp/a.exr")])
            assert node.get_parameter_value("grid")["items"][0]["type"] == "text"
            with patch.object(Display, "_resolve_preview_url_async", return_value="http://x/p.webp") as preview:
                asyncio.run(node.aprocess())
            assert preview.call_args.args[1] == "EXR"
            assert node.get_parameter_value("grid")["items"][0]["type"] == "image"


class TestPreviewFailures:
    def test_unencodable_dict_still_passes_through(self) -> None:
        node = Display(name="d")
        value = {(1, 2): "value"}
        node.set_parameter_value("value", value)
        asyncio.run(node.aprocess())
        assert node.parameter_output_values["value"] == value

    def test_unencodable_dict_in_a_list_shows_in_the_grid(self) -> None:
        node = Display(name="d")
        node.set_parameter_value("value", [{(1, 2): "value"}])
        assert node.get_parameter_value("grid")["items"][0]["type"] == "dict"

    def test_unencodable_custom_type_still_shows(self) -> None:
        node = Display(name="d")
        node.pass_thru_parameter.type = "Agent"
        node.set_parameter_value("value", {(1, 2): "value"})
        assert node.get_parameter_value("json_view")

    def test_preview_keeps_a_layout_chosen_while_it_loaded(self) -> None:
        node = Display(name="d")
        node.set_parameter_value("value", ["a.png"])
        before = node.get_parameter_value("grid")

        async def slow_preview(self_: object, items: list, widget_items: list, publish) -> None:  # noqa: ARG001
            node.set_parameter_value("grid", {**before, "layout": "list"})
            publish([{"type": "image", "url": "http://x/p.webp"}])

        with patch.object(Display, "_resolve_media_items_async", slow_preview):
            asyncio.run(node.aprocess())
        grid = node.get_parameter_value("grid")
        assert grid["layout"] == "list"
        assert grid["items"][0]["url"] == "http://x/p.webp"

    def test_preview_is_dropped_when_flatten_changed_while_it_loaded(self) -> None:
        node = Display(name="d")
        node.set_parameter_value("value", [["a.png"], "b"])
        before = node.get_parameter_value("grid")

        async def slow_preview(self_: object, items: list, widget_items: list, publish) -> None:  # noqa: ARG001
            node.set_parameter_value("grid", {**before, "flatten": False})
            publish([{"type": "image", "url": "stale"}])

        with patch.object(Display, "_resolve_media_items_async", slow_preview):
            asyncio.run(node.aprocess())
        grid = node.get_parameter_value("grid")
        assert grid["flatten"] is False
        assert all(item.get("url") != "stale" for item in grid["items"])
