import json
from typing import Any

from griptape.artifacts import AudioArtifact, ImageArtifact, ImageUrlArtifact
from griptape_nodes.exe_types.core_types import Parameter, ParameterMode, ParameterTypeBuiltin
from griptape_nodes.exe_types.param_types.parameter_dict import ParameterDict
from griptape_nodes.exe_types.param_types.parameter_json import ParameterJson
from griptape_nodes.traits.widget import Widget

from griptape_nodes_library.execution.base_pass_through import BasePassThroughNode
from griptape_nodes_library.lists.flatten_list import flatten as flatten_list
from griptape_nodes_library.lists.grid_items import GridItemSerializer
from griptape_nodes_library.three_d.three_d_artifact import ThreeDArtifact, ThreeDUrlArtifact
from griptape_nodes_library.utils.audio_utils import is_audio_url_artifact
from griptape_nodes_library.utils.video_utils import is_video_url_artifact

# Widget for each declared type, so the display is right as soon as a wire connects, before any value flows.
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


def _display_for(value: Any) -> tuple[str, dict[str, Any]]:
    """Return the parameter type and ui_options that show `value` with the right widget."""
    if isinstance(value, (ImageUrlArtifact, ImageArtifact)):
        return "ImageUrlArtifact", {"display": "image"}
    if is_video_url_artifact(value):
        return "VideoUrlArtifact", {"display": "video"}
    if is_audio_url_artifact(value) or isinstance(value, AudioArtifact):
        return "AudioUrlArtifact", {"display": "audio"}
    if isinstance(value, (ThreeDUrlArtifact, ThreeDArtifact)):
        return "ThreeDUrlArtifact", {"display": "3d"}
    if isinstance(value, dict):
        return "dict", {"multiline": True, "placeholder_text": _PLACEHOLDER}
    if value is None:
        return ParameterTypeBuiltin.ANY.value, {"multiline": True, "placeholder_text": _PLACEHOLDER}
    # shortcut: GLTF and other unrecognized artifacts show as text, add a branch when one needs a viewer.
    return ParameterTypeBuiltin.STR.value, {"multiline": True, "placeholder_text": _PLACEHOLDER}


def _json_view(value: Any) -> Any:
    """Return `value` as plain JSON data for the JSON widget, using str() for anything JSON can't hold."""
    try:
        return json.loads(json.dumps(value, default=str))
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
        self.grid_param.hide = not is_list
        self.json_param.hide = not is_custom
        ui = _TYPE_UI.get((param.type or "").lower())
        if ui is None:
            # Source type is any or unknown, so look at the value.
            _, ui = _display_for(value)
        param.ui_options = ui
        # After ui_options, which replaces the whole dict, hide_property included.
        param.hide_property = is_list or is_custom
        if is_list:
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
        if not isinstance(list_values, list):
            return
        current = self.get_parameter_value(self.grid_param.name) or {}
        widget_items = list(current.get("items", []))
        await self._resolve_media_items_async(
            self._shown_items(list_values, flatten=current.get("flatten", True)),
            widget_items,
            lambda items: self.set_parameter_value(self.grid_param.name, {**current, "items": items}),
        )
