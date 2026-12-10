from typing import Any

from griptape_nodes.exe_types.core_types import (
    Parameter,
    ParameterMode,
    ParameterTypeBuiltin,
)
from griptape_nodes.exe_types.node_types import ControlNode
from griptape_nodes.exe_types.param_types.parameter_dict import ParameterDict
from griptape_nodes.traits.widget import Widget

from griptape_nodes_library.lists.grid_items import (
    _MEDIA_ITEM_TYPES,
    _URL_KEYS,
    GridItemSerializer,
)


class SelectFromGrid(GridItemSerializer, ControlNode):
    """Displays a list of items in a selectable grid widget.

    Accepts a list of strings, image/video/audio artifacts, or dicts. The user
    selects items by clicking thumbnails in the grid. The output is a filtered
    list containing only the selected items in the same format as the input.
    """

    def __init__(self, name: str, metadata: dict[Any, Any] | None = None) -> None:
        super().__init__(name, metadata)

        self.list_input = Parameter(
            name="list",
            input_types=["list"],
            type="list",
            allowed_modes={ParameterMode.INPUT},
            tooltip="List of items to display in the grid. Supports strings, image/video/audio artifacts, and dicts.",
        )
        self.add_parameter(self.list_input)

        self.grid_param = ParameterDict(
            name="grid",
            default_value={
                "items": [],
                "selected_indices": [],
                "columns": 3,
                "layout": "grid",
                "settings": {"multi_select": True},
            },
            tooltip="Interactive grid selector — click items to select them.",
            allowed_modes={ParameterMode.PROPERTY},
            traits={Widget(name="SelectFromGrid", library="Griptape Nodes Library")},
            converters=[self._mirror_grid_state],
            serializable=False,
        )
        self.add_parameter(self.grid_param)

        # What the workflow saves in place of the grid: the same value with each media
        # item's browser URLs replaced by its source path (macro form when the input
        # was a macro). Loading it rebuilds the grid's URLs on this machine.
        # Both sides sync in converters because a workflow load sets values with
        # initial_setup, which skips after_value_set.
        self.grid_state_param = ParameterDict(
            name="grid_state",
            default_value={},
            tooltip="Saved grid selection and layout, with item source paths in place of browser URLs.",
            allowed_modes={ParameterMode.PROPERTY},
            converters=[self._restore_grid_from_state],
            hide=True,
        )
        self.add_parameter(self.grid_state_param)

        self.multi_select = Parameter(
            name="multi_select",
            type="bool",
            default_value=True,
            allowed_modes={ParameterMode.PROPERTY},
            tooltip="Allow selecting multiple items. When disabled, only one item can be selected at a time.",
        )
        self.add_parameter(self.multi_select)

        self.selected_items = Parameter(
            name="selected_items",
            output_type=ParameterTypeBuiltin.ALL.value,
            allowed_modes={ParameterMode.OUTPUT},
            tooltip="The selected items from the grid, in the same format as the input list.",
        )
        self.add_parameter(self.selected_items)

        self.selected_item = Parameter(
            name="selected_item",
            output_type=ParameterTypeBuiltin.ALL.value,
            allowed_modes={ParameterMode.OUTPUT},
            hide_property=True,
            tooltip="The selected item from the grid, in the same format as the input list.",
        )
        self.add_parameter(self.selected_item)
        self.hide_parameter_by_name("selected_item")

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        if parameter.name == self.list_input.name:
            self._sync_grid_items(value)
        elif parameter.name == self.grid_param.name:
            self._update_output_from_grid(value)
        elif parameter.name == self.multi_select.name:
            self._apply_multi_select(bool(value))
        return super().after_value_set(parameter, value)

    async def aprocess(self) -> None:
        list_values = self.get_parameter_value(self.list_input.name) or []
        current = self.get_parameter_value(self.grid_param.name) or {}

        base: dict = {
            "columns": current.get("columns", 3),
            "layout": current.get("layout", "grid"),
            "settings": current.get("settings", {"multi_select": True}),
            "show_labels": current.get("show_labels", True),
            "label_size": current.get("label_size", 10),
        }
        kept_indices = current.get("selected_indices", [])

        # Phase 2 — resolve image previews via the engine's async preview generator,
        # pushing chunk updates so the browser receives thumbnails incrementally.
        widget_items = list(
            current.get("items", [self._with_source(self._serialize_item_placeholder(v), v) for v in list_values])
        )
        await self._resolve_media_items_async(
            list_values,
            widget_items,
            lambda items: self.set_parameter_value(
                self.grid_param.name,
                {**base, "items": items, "selected_indices": kept_indices},
            ),
        )

        # Output selected items
        selected = [list_values[i] for i in kept_indices if isinstance(i, int) and i < len(list_values)]
        is_multi = self.get_parameter_value(self.multi_select.name)
        if is_multi is None:
            is_multi = True
        if is_multi:
            self.parameter_output_values[self.selected_items.name] = selected
        else:
            self.parameter_output_values[self.selected_item.name] = selected[0] if selected else None

    def _sync_grid_items(self, list_values: Any) -> None:
        """Phase 1 — push immediately-serializable items; image items show spinners until aprocess runs."""
        current = self.get_parameter_value(self.grid_param.name) or {}

        base: dict = {
            "columns": current.get("columns", 3),
            "layout": current.get("layout", "grid"),
            "settings": current.get("settings", {"multi_select": True}),
            "show_labels": current.get("show_labels", True),
            "label_size": current.get("label_size", 10),
        }

        if not isinstance(list_values, list):
            self.set_parameter_value(
                self.grid_param.name,
                {**base, "items": [], "selected_indices": []},
            )
            return

        current_len = len(current.get("items", []))
        # All items resolve synchronously in Phase 1 — images get a direct file URL
        # (no thumbnail generation), everything else resolves as normal. aprocess
        # upgrades image cells to engine-generated previews when the node runs.
        phase1_items = [self._with_source(self._serialize_item_sync(item), item) for item in list_values]
        kept_indices = current.get("selected_indices", []) if len(phase1_items) == current_len else []

        self.set_parameter_value(
            self.grid_param.name,
            {**base, "items": phase1_items, "selected_indices": kept_indices},
        )

    def _mirror_grid_state(self, grid_value: Any) -> Any:
        """Converter for the grid: store a URL-free copy as the saved state, and pass the value through.

        Writes parameter_values directly so the state's own converter doesn't rebuild the grid
        from a copy of the value being set.
        """
        if isinstance(grid_value, dict):
            list_values = self.get_parameter_value(self.list_input.name)
            self.parameter_values[self.grid_state_param.name] = self._portable_grid_state(
                grid_value, list_values if isinstance(list_values, list) else []
            )
        return grid_value

    def _restore_grid_from_state(self, state: Any) -> Any:
        """Converter for the saved state: rebuild the grid, resolving each media source to a browser URL."""
        if not isinstance(state, dict) or not state:
            return state
        state = {
            **state,
            "items": [
                {**entry, "source": self._macro_source(entry.get("source", ""))}
                if isinstance(entry, dict) and entry.get("type") in _MEDIA_ITEM_TYPES
                else entry
                for entry in state.get("items", [])
            ],
        }
        current = self.get_parameter_value(self.grid_param.name)
        if isinstance(current, dict) and self._portable_grid_state(current) == state:
            return state
        items = []
        for entry in state["items"]:
            if isinstance(entry, dict) and entry.get("type") in _MEDIA_ITEM_TYPES:
                items.append({**entry, "url": self._resolve_url_string(entry["source"])})
            else:
                items.append(entry)
        self.parameter_values[self.grid_param.name] = {**state, "items": items}
        return state

    @staticmethod
    def _portable_grid_state(grid_value: dict, list_values: list | None = None) -> dict:
        """Return the grid value with each media item's browser URLs replaced by its source path.

        Grids saved before items carried a source take it from the matching list item,
        and failing that keep their URL.
        """
        items = []
        for index, entry in enumerate(grid_value.get("items", [])):
            if isinstance(entry, dict) and entry.get("type") in _MEDIA_ITEM_TYPES:
                if "source" not in entry and list_values and index < len(list_values):
                    entry = SelectFromGrid._with_source(entry, list_values[index])  # noqa: PLW2901
                portable = {key: value for key, value in entry.items() if key not in _URL_KEYS}
                portable["source"] = entry.get("source") or entry.get("url", "")
                items.append(portable)
            else:
                items.append(entry)
        return {**grid_value, "items": items}

    def _apply_multi_select(self, is_multi: bool) -> None:
        """Switch between multi-select and single-select mode."""
        current = self.get_parameter_value(self.grid_param.name) or {}
        settings = dict(current.get("settings", {}))
        settings["multi_select"] = is_multi
        self.set_parameter_value(
            self.grid_param.name,
            {**current, "settings": settings, "selected_indices": []},
        )
        if is_multi:
            self.show_parameter_by_name("selected_items")
            self.hide_parameter_by_name("selected_item")
        else:
            self.hide_parameter_by_name("selected_items")
            self.show_parameter_by_name("selected_item")

    def _update_output_from_grid(self, grid_value: Any) -> None:
        """Update the output parameter when the user changes the selection in the widget."""
        if not isinstance(grid_value, dict):
            return
        selected_indices = grid_value.get("selected_indices", [])
        list_values = self.get_parameter_value(self.list_input.name) or []
        selected = [list_values[i] for i in selected_indices if isinstance(i, int) and i < len(list_values)]
        is_multi = self.get_parameter_value(self.multi_select.name)
        if is_multi is None:
            is_multi = True
        if is_multi:
            self.parameter_output_values[self.selected_items.name] = selected
            self.publish_update_to_parameter(self.selected_items.name, selected)
        else:
            item = selected[0] if selected else None
            self.parameter_output_values[self.selected_item.name] = item
            self.publish_update_to_parameter(self.selected_item.name, item)
