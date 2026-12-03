import json
from typing import Any

from griptape.artifacts import ImageArtifact, ImageUrlArtifact
from griptape_nodes.exe_types.core_types import Parameter, ParameterMode, ParameterTypeBuiltin
from griptape_nodes.exe_types.param_types.parameter_dict import ParameterDict
from griptape_nodes.exe_types.param_types.parameter_json import ParameterJson
from griptape_nodes.files.file import File, FileLoadError
from griptape_nodes.files.path_utils import is_url
from griptape_nodes.retained_mode.events.node_events import SetNodeMetadataRequest
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes
from griptape_nodes.traits.widget import Widget

from griptape_nodes_library.execution.base_pass_through import BasePassThroughNode
from griptape_nodes_library.lists.flatten_list import flatten as flatten_list
from griptape_nodes_library.lists.grid_items import GridItemSerializer, safe_json
from griptape_nodes_library.utils.ffmpeg_utils import extract_video_metadata_structured
from griptape_nodes_library.utils.image_utils import get_image_dimensions_from_artifact
from griptape_nodes_library.utils.preview_kind import PreviewKind, preview_kind

# Widget for each declared type, so the display is right as soon as a wire connects, before any value flows.
# Mirrors the editor's computeMediaNodeSize (src/utils/dropHelpers.ts), which sizes a node for a dropped image
# or video. The numbers are the editor's constants in src/constants/nodeLayout.ts.
_NODE_MIN_WIDTH = 600
_MEDIA_MAX_CANVAS_SIZE = 1024
_MEDIA_NODE_CHROME_HEIGHT = 280
_MEDIA_NODE_HORIZONTAL_PADDING = 80
_MEDIA_NODE_MIN_HEIGHT = 200

# Display has one parameter row where Load Image and Load Video have two (the file path field), so the editor's chrome
# height leaves letterbox bars here. These are estimates, tune them against the rendered node.
_DISPLAY_CHROME_HEIGHT = 232
_THREE_D_VIEWER_SIZE = (800, 600)

# Text and code: the editor's text box fills the node and scrolls, so the height is the wrapped line count times the
# line height, plus the chrome around the box. Code types (yaml, json, xml, html, python) use CodeMirror at 14px,
# which is 20px a line, with a line-number gutter that makes lines wrap sooner, and a label and an Edit button.
# The code chrome was measured from a rendered node: 5 lines of yaml showed 94px of editor in a 300px node, so
# about 206px of chrome, plus a little slack. The plain text numbers are estimates, tune them against the node.
_CODE_TYPES = frozenset({"yaml", "json", "xml", "html", "python", "jsonartifact"})
_CODE_METRICS = (20, 9, 150, 220)  # line height, character width, horizontal padding, chrome height
_TEXT_METRICS = (22, 8, 96, 190)
_TEXT_MIN_HEIGHT = 240
_TEXT_MAX_HEIGHT = 900

_PLACEHOLDER = "The content to display"

_TYPE_UI: dict[str, dict[str, Any]] = {
    "imageurlartifact": {"display": "image"},
    "imageartifact": {"display": "image"},
    "videourlartifact": {"display": "video"},
    "videoartifact": {"display": "video"},
    "audiourlartifact": {"display": "audio"},
    "audioartifact": {"display": "audio"},
    "threedurlartifact": {"display": "3d"},
    "threedartifact": {"display": "3d"},
    "gltfurlartifact": {"display": "3d"},
    "gltfartifact": {"display": "3d"},
    "dict": {"multiline": True, "placeholder_text": _PLACEHOLDER},
    "str": {"multiline": True, "placeholder_text": _PLACEHOLDER},
    "json": {},
    # The editor has its own widget for each of these (getParameterComponent), so the value widget stays.
    "jsonartifact": {},
    "yaml": {},
    "xml": {},
    "html": {},
    "python": {},
    "urlartifact": {},
    "sequence": {},
    "status": {},
    "button": {},
    "splaturlartifact": {},
    "splatartifact": {},
}

# Types that say nothing about the value, so the value decides. Sources like Get From List declare "all".
_UNDECLARED_TYPES = frozenset({ParameterTypeBuiltin.ANY.value, ParameterTypeBuiltin.ALL.value})

# Types the editor already draws, or that are not a value to draw.
_NATIVE_WIDGET_TYPES = frozenset(
    {
        *_UNDECLARED_TYPES,
        ParameterTypeBuiltin.CONTROL_TYPE.value,
        ParameterTypeBuiltin.INT.value,
        ParameterTypeBuiltin.FLOAT.value,
        ParameterTypeBuiltin.BOOL.value,
        "",
    }
)


# The type and ui_options of the preview parameter for each kind of value the viewer is chosen from.
_KIND_UI: dict[PreviewKind, tuple[str, dict[str, Any]]] = {
    PreviewKind.IMAGE: ("ImageUrlArtifact", {"display": "image"}),
    PreviewKind.VIDEO: ("VideoUrlArtifact", {"display": "video"}),
    PreviewKind.AUDIO: ("AudioUrlArtifact", {"display": "audio"}),
    PreviewKind.THREE_D: ("ThreeDUrlArtifact", {"display": "3d"}),
    PreviewKind.SPLAT: ("SplatUrlArtifact", {}),
}


# Shown in the value parameter when a value has no viewer of its own.
_TEXT_UI: dict[str, Any] = {"multiline": True, "placeholder_text": _PLACEHOLDER}


def compute_media_node_size(
    natural_width: int, natural_height: int, chrome_height: int = _MEDIA_NODE_CHROME_HEIGHT
) -> dict[str, int]:
    """Return the node size the editor gives a dropped image or video of this size.

    `chrome_height` is the space above and below the media for the header, parameter rows and handle.
    """
    scale = min(1.0, _MEDIA_MAX_CANVAS_SIZE / max(natural_width, natural_height))
    scaled_width = natural_width * scale
    if scaled_width < _NODE_MIN_WIDTH:
        node_width = _NODE_MIN_WIDTH
        display_height = natural_height * ((_NODE_MIN_WIDTH - _MEDIA_NODE_HORIZONTAL_PADDING) / natural_width)
    else:
        node_width = round(scaled_width)
        display_height = natural_height * scale
    return {
        "width": node_width,
        "height": max(_MEDIA_NODE_MIN_HEIGHT, round(display_height) + chrome_height),
    }


def compute_text_node_height(text: str, node_width: int, *, code: bool = False) -> int:
    """Estimate the node height that shows `text` without a scroll bar, from its wrapped line count."""
    line_height, char_width, padding, chrome = _CODE_METRICS if code else _TEXT_METRICS
    chars_per_line = max(20, (node_width - padding) // char_width)
    lines = sum(max(1, -(-len(line) // chars_per_line)) for line in text.split("\n"))
    return min(_TEXT_MAX_HEIGHT, max(_TEXT_MIN_HEIGHT, lines * line_height + chrome))


def _without_url(fit: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in fit.items() if name != "url"}


def _json_view(value: Any) -> Any:
    """Return `value` as plain JSON data for the JSON widget, using str() for anything JSON can't hold."""
    try:
        return json.loads(safe_json(value))
    except ValueError:
        return str(value)


def _is_list_type(type_name: str | None) -> bool:
    return (type_name or "").lower().split("[")[0] == "list"


class Display(GridItemSerializer, BasePassThroughNode):
    """Shows whatever is connected, picking the widget from the connected type or the value."""

    pass_thru_parameter_name = "value"
    pass_thru_parameter_tooltip = "Anything to display: image, video, audio, 3D, text, numbers, a dictionary, or a list"

    def __init__(self, name: str, metadata: dict[Any, Any] | None = None) -> None:
        super().__init__(name, metadata)
        self.pass_thru_parameter.allowed_modes = {ParameterMode.INPUT, ParameterMode.PROPERTY, ParameterMode.OUTPUT}
        self.pass_thru_parameter.hide_property = False
        # A workflow load sets values without calling after_value_set, so the display is driven from a converter.
        self.pass_thru_parameter.add_converter(self._show_on_set)
        # The grid widget reads a dict of thumbnail entries, not the wire's list, so lists get their own parameter.
        self.grid_param = ParameterDict(
            name="grid",
            default_value={
                "items": [],
                "selected_indices": [],
                "columns": 3,
                "layout": "masonry",
                "flatten": True,
                "settings": {"selectable": False},
            },
            tooltip="The connected list as a grid of thumbnails.",
            allowed_modes={ParameterMode.PROPERTY},
            traits={Widget(name="SelectFromGrid", library="Griptape Nodes Library")},
            serializable=False,
            hide=True,
        )
        self.add_parameter(self.grid_param)
        # The flatten choice the grid was last built with, so a toggle in the widget rebuilds it once.
        self._synced_flatten = True
        # Custom types (Agent, Ruleset, ...) have no editor widget, and the engine reads `type` as the value's type,
        # so `value` keeps its type and the data is shown in a JSON parameter of its own.
        self.json_param = ParameterJson(
            name="json_view",
            tooltip="The connected value as JSON.",
            allowed_modes={ParameterMode.PROPERTY},
            serializable=False,
            hide=True,
        )
        self.add_parameter(self.json_param)
        # On a wire that declares no type (all, any), the editor picks the widget from the parameter's type, so the
        # value can't carry the viewer. This parameter takes the type of what the value is, and shows it.
        self.preview_param = Parameter(
            name="preview",
            type=_KIND_UI[PreviewKind.IMAGE][0],
            tooltip="The connected value in a viewer.",
            allowed_modes={ParameterMode.PROPERTY},
            serializable=False,
            hide=True,
        )
        self.add_parameter(self.preview_param)

    def _active_display(self) -> str | None:
        """The viewer showing the value, from the preview parameter when it is shown, else from the value's own."""
        shown = self.pass_thru_parameter if self.preview_param.hide else self.preview_param
        return (shown.ui_options or {}).get("display")

    @staticmethod
    def _media_url(value: Any) -> str | None:
        """The url of an artifact object, or of the dict an artifact travels as, or None."""
        url = value.get("value") if isinstance(value, dict) else getattr(value, "value", None)
        return url if isinstance(url, str) and url else None

    def _media_size(self, value: Any, kind: str) -> tuple[int, int] | None:
        """The pixel size of an image or video value, or None when it can't be measured.

        `kind` is the viewer chosen for the value. The value may be an artifact or the dict an artifact
        travels as, so the size comes from its url either way.
        """
        if isinstance(value, ImageArtifact):
            width, height = value.width, value.height
        else:
            url = self._media_url(value)
            if url is None:
                return None
            try:
                path = File(url).resolve()
                # Media on another host would be downloaded while the engine waits on this value set.
                if is_url(path):
                    return None
                if kind == "image":
                    width, height = get_image_dimensions_from_artifact(ImageUrlArtifact(url))
                else:
                    dimensions = extract_video_metadata_structured(path).dimensions
                    width, height = dimensions.width, dimensions.height
            except (FileLoadError, ValueError, OSError, RuntimeError):
                # RuntimeError is a missing ffprobe. The node keeps its size.
                return None
        return (width, height) if width > 0 and height > 0 else None

    def _fit_target(self, value: Any) -> tuple[dict[str, int], dict[str, Any]] | None:
        """The node size that suits `value` and the key that says what it was computed from, or None.

        The viewer picked for the value decides, not the value's class, because a dict can be a 3D model,
        an image, or JSON. A list shows in the grid and has no size to fit.
        """
        # A type with no viewer of its own shows in the JSON view, and its size is not ours to guess.
        if self._showing_custom_type():
            return None
        display = self._active_display()
        if display == "3d":
            return compute_media_node_size(*_THREE_D_VIEWER_SIZE, _DISPLAY_CHROME_HEIGHT), {"kind": "3d"}
        if display in ("image", "video"):
            url = self._media_url(value)
            if url is not None and (self.metadata.get("display_fit") or {}).get("url") == url:
                # The media the node was last fitted to. Reading it again would cost a full image load or an
                # ffprobe call, possibly over HTTP, to learn nothing.
                return None
            media = self._media_size(value, display)
            if media is None:
                return None
            key = {"width": media[0], "height": media[1], **({"url": url} if url else {})}
            return compute_media_node_size(*media, _DISPLAY_CHROME_HEIGHT), key
        if display is not None or isinstance(value, list) or not self.preview_param.hide:
            return None
        text = safe_json(value, indent=2) if isinstance(value, dict) else value
        if isinstance(text, str) and text.strip():
            width = max(_NODE_MIN_WIDTH, (self.metadata.get("size") or {}).get("width", 0))
            code = (self.pass_thru_parameter.type or "").lower() in _CODE_TYPES
            size = {"width": width, "height": compute_text_node_height(text, width, code=code)}
            # Keyed by the resulting height, so only a change in the wrapped line count resizes the node.
            return size, {"text_height": size["height"], "width": width}
        return None

    def _fit_to_value(self, value: Any) -> None:
        """Size the node to a newly set image, video, 3D model or text, as the editor does for a dropped file.

        Skipped when the value gives the same fit as last time, so a size you set by hand survives a rerun.
        Not called on a workflow load, which doesn't run after_value_set.
        """
        target = self._fit_target(value)
        if target is None:
            return
        size, key = target
        stored = self.metadata.get("display_fit") or {}
        if _without_url(key) == _without_url(stored):
            if "url" in key and key["url"] != stored.get("url"):
                # Different media of the same size. Remember it so a rerun doesn't measure it, and leave the size.
                GriptapeNodes.handle_request(SetNodeMetadataRequest(node_name=self.name, metadata={"display_fit": key}))
            return
        GriptapeNodes.handle_request(
            SetNodeMetadataRequest(node_name=self.name, metadata={"size": size, "display_fit": key})
        )

    def _showing_list(self, value: Any) -> bool:
        param = self.pass_thru_parameter
        if param.type and param.type.lower() not in _UNDECLARED_TYPES:
            return _is_list_type(param.type)
        return isinstance(value, list)

    def _showing_custom_type(self) -> bool:
        type_name = (self.pass_thru_parameter.type or "").lower()
        return not (_is_list_type(type_name) or type_name in _TYPE_UI or type_name in _NATIVE_WIDGET_TYPES)

    def _show_on_set(self, value: Any) -> Any:
        """Converter on `value`: show what is being set. Converters run on a workflow load, hooks do not."""
        self._apply_display(value)
        return value

    def _apply_display(self, value: Any) -> None:
        param = self.pass_thru_parameter
        is_list = self._showing_list(value)
        is_custom = not is_list and self._showing_custom_type()
        ui = _TYPE_UI.get((param.type or "").lower())
        # Source type is any or unknown, so the value decides. A path string is text here, as it is on a str wire.
        kind = None if ui is not None or is_list or is_custom or isinstance(value, str) else preview_kind(value)
        self.grid_param.hide = not is_list
        self.json_param.hide = not is_custom
        self.preview_param.hide = kind is None
        if ui is None:
            ui = {} if kind else _TEXT_UI
        param.ui_options = ui
        # After ui_options, which replaces the whole dict, hide_property included.
        param.hide_property = is_list or is_custom or kind is not None
        if kind is not None:
            type_name, preview_ui = _KIND_UI[kind]
            self.preview_param.type = type_name
            self.preview_param.output_type = type_name
            self.preview_param.ui_options = preview_ui
            self.set_parameter_value(self.preview_param.name, value)
        elif is_list:
            self._sync_grid_items(value)
        elif is_custom:
            self.set_parameter_value(self.json_param.name, _json_view(value))

    def _sync_grid_items(self, list_values: Any) -> None:
        """Show every item right away; images get engine previews when the node runs."""
        current = self.get_parameter_value(self.grid_param.name) or {}
        flatten = current.get("flatten", True)
        shown = self._shown_items(list_values, flatten=flatten)
        # The widget offers the Flatten checkbox only when there is a nested list to flatten.
        has_nested = isinstance(list_values, list) and any(isinstance(value, list) for value in list_values)
        self._synced_flatten = flatten
        self.set_parameter_value(
            self.grid_param.name,
            {
                **current,
                "items": [self._with_source(self._serialize_item_sync(item), item) for item in shown],
                "selected_indices": [],
                "flatten": flatten,
                "settings": {**current.get("settings", {}), "can_flatten": has_nested},
            },
        )

    @staticmethod
    def _shown_items(list_values: Any, *, flatten: bool) -> list[Any]:
        if not isinstance(list_values, list):
            return []
        return flatten_list(list_values, 0) if flatten else list_values

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        if parameter is self.pass_thru_parameter:
            self._fit_to_value(value)
        if parameter is self.grid_param and isinstance(value, dict):
            list_values = self.get_parameter_value(self.pass_thru_parameter.name)
            if isinstance(list_values, list) and value.get("flatten", True) != self._synced_flatten:
                self._sync_grid_items(list_values)
        return super().after_value_set(parameter, value)

    def _resolve_types(self) -> None:
        super()._resolve_types()
        self._apply_display(self.get_parameter_value(self.pass_thru_parameter.name))

    async def aprocess(self) -> None:
        self._apply_display(self.get_parameter_value(self.pass_thru_parameter.name))
        super().process()
        list_values = self.get_parameter_value(self.pass_thru_parameter.name)
        # A list on a json or Sequence wire shows in that type's widget, so the grid has nothing to preview.
        if not isinstance(list_values, list) or not self._showing_list(list_values):
            return
        current = self.get_parameter_value(self.grid_param.name) or {}
        widget_items = list(current.get("items", []))

        def publish(items: list[dict[str, Any]]) -> None:
            # Previews take time. Build on the grid as it is now, so a layout the user chose while they loaded
            # survives, and drop them if the list or the flatten choice changed, which rebuilt the items.
            latest = self.get_parameter_value(self.grid_param.name) or {}
            if self.get_parameter_value(self.pass_thru_parameter.name) is not list_values or latest.get(
                "flatten", True
            ) != current.get("flatten", True):
                return
            self.set_parameter_value(self.grid_param.name, {**latest, "items": items})

        await self._resolve_media_items_async(
            self._shown_items(list_values, flatten=current.get("flatten", True)),
            widget_items,
            publish,
        )
