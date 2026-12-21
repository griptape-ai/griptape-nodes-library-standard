from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from typing import Any

from griptape_nodes.exe_types.core_types import BadgeVariantType, Parameter, ParameterMessage, ParameterMode
from griptape_nodes.exe_types.node_types import DataNode
from griptape_nodes.exe_types.param_types.parameter_audio import ParameterAudio
from griptape_nodes.exe_types.param_types.parameter_button import ParameterButton
from griptape_nodes.exe_types.param_types.parameter_dict import ParameterDict
from griptape_nodes.exe_types.param_types.parameter_image import ParameterImage
from griptape_nodes.exe_types.param_types.parameter_int import ParameterInt
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.exe_types.param_types.parameter_video import ParameterVideo
from griptape_nodes.traits.button import Button, ButtonDetailsMessagePayload
from griptape_nodes.traits.options import Options
from griptape_nodes.traits.widget import Widget

from griptape_nodes_library.assets import (
    ASSET_GROUP_TYPE_AIGC,
    ASSET_GROUP_TYPE_LIVENESS_FACE,
    ASSET_KIND_AUDIO,
    ASSET_KIND_IMAGE,
    ASSET_KIND_VIDEO,
    ASSET_KINDS,
    ASSET_MODERATION_DEFAULT,
    ASSET_PROJECT_DEFAULT,
    create_registered_provider_asset_reference,
    reference_type_name_for_kind,
)
from griptape_nodes_library.assets.modelark_library_client import (
    delete_modelark_asset,
    disambiguate_labels,
    fetch_modelark_groups,
    fetch_modelark_library,
    find_label_by_id,
    resolve_picked_label,
    stale_selection_label,
)
from griptape_nodes_library.proxy.proxy_api_key_providers import BYTEPLUS_MODELARK_ASSETS
from griptape_nodes_library.proxy.proxy_auth_provider_parameter import secrets_set

logger = logging.getLogger("griptape_nodes")

__all__ = ["ModelArkAssetLibrary"]

# asset_kind -> the preview param that shows media of that kind.
_KIND_TO_PREVIEW_PARAM: dict[str, str] = {
    ASSET_KIND_IMAGE: "preview_image",
    ASSET_KIND_VIDEO: "preview_video",
    ASSET_KIND_AUDIO: "preview_audio",
}

# asset_kind -> the SelectFromGrid widget's cell type for that kind.
_KIND_TO_GALLERY_TYPE: dict[str, str] = {
    ASSET_KIND_IMAGE: "image",
    ASSET_KIND_VIDEO: "video",
    ASSET_KIND_AUDIO: "audio",
}
_GALLERY_COLUMNS = 4

_GROUP_TYPE_CHOICES = ["Virtual portraits", "Real people"]
_GROUP_TYPE_LABEL_TO_VALUE: dict[str, str] = {
    "Virtual portraits": ASSET_GROUP_TYPE_AIGC,
    "Real people": ASSET_GROUP_TYPE_LIVENESS_FACE,
}

_STATUS_ALL = "All"
_STATUS_CHOICES = ["Active", "Processing", "Failed", _STATUS_ALL]
_STATUS_DEFAULT = "Active"

_ALL_GROUPS_LABEL = "All groups"
# (group_id, group_type) for "All groups": no group filter is sent to the library route.
_ALL_GROUPS_VALUE = ("", "")

# Sentinel for "nothing is selected" -- an empty result set, every result filtered out by an
# unrecognized type, or a selection deliberately cleared (e.g. after a delete).
_NO_ASSETS_LABEL = "No asset selected"
_NO_ASSET_VALUE = ("", "")

_CREDENTIALS_MESSAGE_NAME = "credentials_message"
_PAGE_MESSAGE_NAME = "page_message"
_STATUS_MESSAGE_NAME = "status_message"
_DELETE_REVERIFY_MESSAGE_NAME = "delete_reverify_message"

_REFRESH_BUTTON_LABEL = "Refresh Assets"
_DELETE_BUTTON_LABEL = "Delete Asset"
_STALE_SELECTION_MESSAGE = "The selected asset isn't in the current results."
_STALE_GROUP_MESSAGE = "The selected group isn't in the current results."
_PICK_UNRESOLVED_MESSAGE = "Refresh the list, then choose again."


def _total_pages(payload: dict[str, Any]) -> int:
    total = payload.get("total") or 0
    page_size = payload.get("page_size") or 1
    return max(1, -(-total // page_size))


class ModelArkAssetLibrary(DataNode):
    """Browse, preview, and reuse private assets already registered in your own ModelArk account.

    This node only works with your own ModelArk account (BytePlus access key + secret key in
    Settings → Secrets); it has no Griptape-account mode, because the Griptape account holds no
    browsable asset library. Without those secrets set, it shows a badge linking to Settings and
    lists nothing.

    Filter by group type (virtual-portrait vs. real-person groups), a specific group, status, and
    name, then pick an asset from the results, either in the dropdown or by clicking its thumbnail
    in the gallery of the current page. Connect the output into a Seedance reference input
    to reuse it without re-registering it.

    Deleting an asset takes two clicks on Delete Asset: the first arms it (the button names the
    asset and turns destructive), the second actually deletes it. Any other change -- a different
    filter, a different selection -- disarms it first.

    Inputs: none (all filters are node properties).

    Outputs:
        - asset_reference: A reference to the selected asset, ready to plug into a Seedance
          reference input.
        - asset_id (str): The selected asset's ModelArk id.
    """

    # Every attribute reassigned (by identity) from after_value_set/before_value_set, directly or
    # through the fetch/reconcile methods those call -- see the strict-mode state-outside-parameters
    # rule.
    attributes_outside_parameters = frozenset(
        {
            "_group_lookup",
            "_asset_lookup",
            "_last_items",
            "_delete_armed",
            "_previous_group_label",
            "_previous_asset_label",
            "_syncing_choices",
        }
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.category = "video/seedance"
        self.description = "Browse, preview, and reuse private assets in your own ModelArk account"

        # Reconciled on every fetch; `after_value_set` on "group"/"asset" reads from these rather
        # than re-deriving from a label, which is the only thing a renamed group/asset changes.
        self._group_lookup: dict[str, tuple[str, str]] = {_ALL_GROUPS_LABEL: _ALL_GROUPS_VALUE}
        self._asset_lookup: dict[str, tuple[str, str]] = {_NO_ASSETS_LABEL: _NO_ASSET_VALUE}
        # The last successfully fetched page, so picking a different already-listed asset from
        # the dropdown can update the preview/status without a new network call.
        self._last_items: list[dict[str, Any]] = []
        # True between the first and second Delete Asset click; see _arm_delete/_disarm_delete.
        self._delete_armed = False
        # The "group"/"asset" dropdown's own value just before the set now in progress, captured
        # in before_value_set; see resolve_picked_label.
        self._previous_group_label: str | None = None
        self._previous_asset_label: str | None = None
        # True while this node is driving its own dropdown (a fetch reconciling choices, or a
        # filter resetting it), so the resulting "group"/"asset" after_value_set does not treat
        # it as a user pick and issue a redundant fetch of its own.
        self._syncing_choices = False

        self._add_credentials_message()
        self._add_filter_parameters()
        self._add_gallery_parameter()
        self._add_asset_parameter()
        self._add_preview_parameters()
        self._add_status_message()
        self._add_delete_button()
        self._add_output_parameters()

        self._update_credentials_message()

    # --- construction ------------------------------------------------------------------------

    def _add_credentials_message(self) -> None:
        secret_names = " and ".join(BYTEPLUS_MODELARK_ASSETS.secret_names)
        settings_link = f"#settings-secrets?filter={BYTEPLUS_MODELARK_ASSETS.secret_names[0]}"
        self.add_node_element(
            ParameterMessage(
                name=_CREDENTIALS_MESSAGE_NAME,
                variant="info",
                title=f"{BYTEPLUS_MODELARK_ASSETS.provider_name} credentials",
                value=(
                    f"This node only lists assets in your own ModelArk account. Set {secret_names} in "
                    f"[Settings → Secrets]({settings_link}) to use it."
                ),
                button_link=settings_link,
                button_text="Open Secrets",
                button_icon="key",
                markdown=True,
                hide=True,
            )
        )

    def _add_filter_parameters(self) -> None:
        self.add_parameter(
            ParameterString(
                name="group_type",
                default_value=_GROUP_TYPE_CHOICES[0],
                tooltip="Whether to browse virtual-portrait (AIGC) or real-person (LivenessFace) assets",
                allowed_modes={ParameterMode.PROPERTY},
                ui_options={"display_name": "Group Type"},
                traits={Options(choices=_GROUP_TYPE_CHOICES)},
            )
        )
        self.add_parameter(
            ParameterString(
                name="group",
                default_value=_ALL_GROUPS_LABEL,
                tooltip="The ModelArk group to filter by",
                allowed_modes={ParameterMode.PROPERTY},
                ui_options={"display_name": "Group"},
                traits={Options(choices=[_ALL_GROUPS_LABEL])},
            )
        )
        self.add_parameter(
            ParameterString(
                name="group_id",
                default_value="",
                tooltip="Internal: the selected ModelArk group's id.",
                allowed_modes={ParameterMode.PROPERTY},
                hide=True,
                hide_property=True,
            )
        )
        self.add_parameter(
            ParameterString(
                name="project_name",
                default_value=ASSET_PROJECT_DEFAULT,
                tooltip="The ModelArk project to browse",
                allowed_modes={ParameterMode.PROPERTY},
                ui_options={"display_name": "Project"},
            )
        )
        self.add_parameter(
            ParameterString(
                name="status",
                default_value=_STATUS_DEFAULT,
                tooltip="The asset status to filter by",
                allowed_modes={ParameterMode.PROPERTY},
                ui_options={"display_name": "Status"},
                traits={Options(choices=_STATUS_CHOICES)},
            )
        )
        self.add_parameter(
            ParameterString(
                name="name",
                default_value="",
                tooltip=f"Filter assets by name. Applies when you click {_REFRESH_BUTTON_LABEL}, not as you type.",
                allowed_modes={ParameterMode.PROPERTY},
                ui_options={"display_name": "Name"},
            )
        )
        self.add_node_element(
            ParameterButton(
                name="refresh",
                label=_REFRESH_BUTTON_LABEL,
                icon="refresh-cw",
                variant="default",
                on_click=self._on_refresh_clicked,
            )
        )
        self.add_parameter(
            ParameterInt(
                name="page",
                default_value=1,
                min_val=1,
                tooltip="The page of results to show",
                allowed_modes={ParameterMode.PROPERTY},
                ui_options={"display_name": "Page"},
            )
        )
        self._page_message = ParameterMessage(
            name=_PAGE_MESSAGE_NAME,
            variant="info",
            title="Page",
            value=f"Click {_REFRESH_BUTTON_LABEL} to load your assets.",
        )
        self.add_node_element(self._page_message)

    def _add_gallery_parameter(self) -> None:
        # Not serializable: preview URLs are signed and expire, so a saved workflow rebuilds the
        # gallery from a fresh fetch instead of restoring dead links.
        self.add_parameter(
            ParameterDict(
                name="gallery",
                default_value={
                    "items": [],
                    "selected_indices": [],
                    "columns": _GALLERY_COLUMNS,
                    "layout": "grid",
                    "settings": {"multi_select": False},
                },
                tooltip="The assets on the current page. Click one to select it.",
                allowed_modes={ParameterMode.PROPERTY},
                ui_options={"display_name": "Assets"},
                traits={Widget(name="SelectFromGrid", library="Griptape Nodes Library")},
                serializable=False,
            )
        )

    def _add_asset_parameter(self) -> None:
        self.add_parameter(
            ParameterString(
                name="asset",
                default_value=_NO_ASSETS_LABEL,
                tooltip="The ModelArk asset to use",
                allowed_modes={ParameterMode.PROPERTY},
                ui_options={"display_name": "Asset"},
                traits={Options(choices=[_NO_ASSETS_LABEL])},
            )
        )
        # Visible as an output pin (the node's asset_id output) but hidden from the property
        # panel, since the dropdown above is what the user actually edits.
        self.add_parameter(
            ParameterString(
                name="asset_id",
                default_value="",
                tooltip="The selected asset's ModelArk id.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.OUTPUT},
                ui_options={"display_name": "Asset Id"},
                hide_property=True,
            )
        )
        self.add_parameter(
            ParameterString(
                name="asset_kind",
                default_value=ASSET_KIND_IMAGE,
                tooltip="Internal: the selected ModelArk asset's kind.",
                allowed_modes={ParameterMode.PROPERTY},
                hide=True,
                hide_property=True,
            )
        )

    def _add_preview_parameters(self) -> None:
        # Display-only: not connectable, not user-editable. Shown one at a time, matching the
        # selected asset's kind (see _update_preview_visibility).
        common_kwargs = {
            "default_value": None,
            "allowed_modes": {ParameterMode.PROPERTY},
            "settable": False,
            "clickable_file_browser": False,
        }
        self.add_parameter(
            ParameterImage(
                name="preview_image",
                tooltip="A preview of the selected asset",
                ui_options={"display_name": "Preview"},
                **common_kwargs,
            )
        )
        self.add_parameter(
            ParameterVideo(
                name="preview_video",
                tooltip="A preview of the selected asset",
                ui_options={"display_name": "Preview"},
                **common_kwargs,
            )
        )
        self.add_parameter(
            ParameterAudio(
                name="preview_audio",
                tooltip="A preview of the selected asset",
                ui_options={"display_name": "Preview"},
                **common_kwargs,
            )
        )
        self._update_preview_visibility()

    def _add_status_message(self) -> None:
        self._status_message = ParameterMessage(
            name=_STATUS_MESSAGE_NAME,
            variant="info",
            title="Asset Status",
            value="No asset selected.",
        )
        self.add_node_element(self._status_message)

    def _add_delete_button(self) -> None:
        self._delete_button = ParameterButton(
            name="delete_asset",
            label=_DELETE_BUTTON_LABEL,
            icon="trash-2",
            variant="secondary",
            on_click=self._on_delete_clicked,
        )
        self.add_node_element(self._delete_button)
        self.add_node_element(
            ParameterMessage(
                name=_DELETE_REVERIFY_MESSAGE_NAME,
                variant="warning",
                title="Real-person asset",
                value=(
                    "Deleting this asset means ModelArk will need this person to verify again in "
                    "the console before you can re-add them."
                ),
                hide=True,
            )
        )

    def _add_output_parameters(self) -> None:
        initial_type = reference_type_name_for_kind(ASSET_KIND_IMAGE)
        self._asset_reference_param = Parameter(
            name="asset_reference",
            type=initial_type,
            output_type=initial_type,
            default_value=None,
            tooltip="A reference to the selected asset. Connect into a Seedance reference input.",
            allowed_modes={ParameterMode.OUTPUT},
            settable=False,
            ui_options={"display_name": "Asset Reference", "pulse_on_run": True},
        )
        self.add_parameter(self._asset_reference_param)

    # --- filter / selection change handling ---------------------------------------------------

    def before_value_set(self, parameter: Parameter, value: Any) -> Any:
        # Captured here, before the assignment: by the time after_value_set runs, get_parameter_value
        # already returns the *new* value, so this is the only point with access to the old one.
        if parameter.name == "group":
            self._previous_group_label = self.get_parameter_value("group")
        elif parameter.name == "asset":
            self._previous_asset_label = self.get_parameter_value("asset")
        return super().before_value_set(parameter, value)

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        # Delete is only ever clicked, never set via after_value_set, so any arrival here is a
        # filter/selection change -- the Delete confirmation must not outlive it.
        self._disarm_delete()

        match parameter.name:
            case "group_type" | "project_name":
                with self._suspend_refetch():
                    self.set_parameter_value("group_id", "")
                    self._update_option_choices("group", [_ALL_GROUPS_LABEL], _ALL_GROUPS_LABEL)
                self._group_lookup = {_ALL_GROUPS_LABEL: _ALL_GROUPS_VALUE}
                self._reset_page()
                self._refresh()
            case "group":
                self._select_group(value)
            case "status":
                self._reset_page()
                self._refresh_library()
            case "page":
                if not self._syncing_choices:
                    self._refresh_library()
            case "asset":
                self._select_asset(value)
            case "gallery":
                self._select_from_gallery(value)
            case _:
                # Other parameters (name, hidden ids, outputs) do not drive a refetch.
                pass

        return super().after_value_set(parameter, value)

    @contextlib.contextmanager
    def _suspend_refetch(self) -> Iterator[None]:
        """Mark a "group"/"asset" value change this node is driving itself as not a user pick.

        `_update_option_choices` always calls `set_parameter_value`, even when the value it is
        setting is already current, so every fetch-driven reconciliation re-enters
        `after_value_set("group")`/`after_value_set("asset")`. Without this guard that re-entrant
        call would issue its own library fetch on top of the one already in progress.
        """
        previous = self._syncing_choices
        self._syncing_choices = True
        try:
            yield
        finally:
            self._syncing_choices = previous

    def _select_group(self, label: str) -> None:
        current = (self.get_parameter_value("group_id") or "", "")
        resolved = resolve_picked_label(
            self._group_lookup, label, previous_label=self._previous_group_label, current=current
        )
        if resolved is None:
            self.set_parameter_value("group_id", "")
            self._set_group_badge(_PICK_UNRESOLVED_MESSAGE, variant="warning")
        else:
            group_id, _group_type = resolved
            self.set_parameter_value("group_id", group_id)
            self._clear_group_badge()
        if not self._syncing_choices:
            self._reset_page()
            self._refresh_library()

    def _reset_page(self) -> None:
        """A filter change shows its first page; the caller does the one refetch."""
        with self._suspend_refetch():
            self.set_parameter_value("page", 1)

    def _select_asset(self, label: str) -> None:
        """Apply an already-fetched asset choice: update hidden ids, preview, and the output."""
        current = (self.get_parameter_value("asset_id") or "", self.get_parameter_value("asset_kind") or "")
        resolved = resolve_picked_label(
            self._asset_lookup, label, previous_label=self._previous_asset_label, current=current
        )
        if resolved is None:
            self.set_parameter_value("asset_id", "")
            self.set_parameter_value("asset_kind", "")
            self._set_asset_badge(_PICK_UNRESOLVED_MESSAGE, variant="warning")
        else:
            asset_id, asset_kind = resolved
            self.set_parameter_value("asset_id", asset_id)
            self.set_parameter_value("asset_kind", asset_kind)
            self._clear_asset_badge()

        self._update_preview_visibility()
        self._update_output_type()
        asset_id = self.get_parameter_value("asset_id") or ""
        item = next((i for i in self._last_items if str(i.get("asset_id") or "") == asset_id), None)
        self._update_preview_and_status(item)
        self._update_gallery()
        self._publish_asset_reference()

    def _group_type_value(self) -> str:
        label = self.get_parameter_value("group_type") or _GROUP_TYPE_CHOICES[0]
        return _GROUP_TYPE_LABEL_TO_VALUE.get(label, ASSET_GROUP_TYPE_AIGC)

    def _project_name_value(self) -> str:
        return self.get_parameter_value("project_name") or ASSET_PROJECT_DEFAULT

    # --- credentials ---------------------------------------------------------------------------

    def _has_credentials(self) -> bool:
        return secrets_set(BYTEPLUS_MODELARK_ASSETS)

    def _update_credentials_message(self) -> None:
        if self._has_credentials():
            self.hide_message_by_name(_CREDENTIALS_MESSAGE_NAME)
        else:
            self.show_message_by_name(_CREDENTIALS_MESSAGE_NAME)

    # --- fetching -------------------------------------------------------------------------------

    def _refresh(self) -> None:
        """Refetch groups (scoped to the selected group type) and the asset library; never raises."""
        self._update_credentials_message()
        if not self._has_credentials():
            return
        self._refresh_groups()
        self._refresh_library()

    def _refresh_groups(self) -> None:
        if not self._has_credentials():
            return
        items, error = fetch_modelark_groups(
            project_name=self._project_name_value(), group_type=self._group_type_value()
        )
        if error is not None:
            self._set_group_badge(error, variant="warning")
            return
        self._apply_fetched_groups(items or [])

    def _refresh_library(self, *, clear_selection: bool = False) -> None:
        if not self._has_credentials():
            return
        status = self.get_parameter_value("status") or _STATUS_DEFAULT
        page = self.get_parameter_value("page") or 1
        payload, error = fetch_modelark_library(
            project_name=self._project_name_value(),
            group_type=self._group_type_value(),
            group_id=self.get_parameter_value("group_id") or None,
            status=None if status == _STATUS_ALL else status,
            name=self.get_parameter_value("name") or None,
            page=page,
        )
        if error is not None:
            self._set_asset_badge(error, variant="warning")
            return
        # A delete or a narrower name filter can leave the current page past the end.
        last_page = _total_pages(payload or {})
        if page > last_page:
            with self._suspend_refetch():
                self.set_parameter_value("page", last_page)
            self._refresh_library(clear_selection=clear_selection)
            return
        self._apply_fetched_library(payload or {}, clear_selection=clear_selection)

    def _on_refresh_clicked(self, _button: Button, _details: ButtonDetailsMessagePayload) -> None:
        self._refresh()

    # --- group filter reconciliation ------------------------------------------------------------

    def _build_group_choices(self, items: list[dict[str, Any]]) -> tuple[list[str], dict[str, tuple[str, str]]]:
        labels, lookup = disambiguate_labels(
            items,
            label_fn=lambda item: str(item.get("name") or item.get("group_id")),
            id_fn=lambda item: str(item.get("group_id") or ""),
            extra_fn=lambda item: item.get("group_type") or ASSET_GROUP_TYPE_AIGC,
        )
        choices = [_ALL_GROUPS_LABEL, *labels]
        lookup = {_ALL_GROUPS_LABEL: _ALL_GROUPS_VALUE, **lookup}
        return choices, lookup

    def _apply_fetched_groups(self, items: list[dict[str, Any]]) -> None:
        choices, lookup = self._build_group_choices(items)
        saved_group_id = self.get_parameter_value("group_id") or ""
        default_label = _ALL_GROUPS_LABEL
        found = True
        if saved_group_id:
            resolved_label = find_label_by_id(lookup, saved_group_id)
            found = resolved_label is not None
            default_label = resolved_label or _ALL_GROUPS_LABEL

        self._group_lookup = lookup
        with self._suspend_refetch():
            self._update_option_choices("group", choices, default_label)

        if not found:
            # Not necessarily deleted: it may just be on a page this (unpaginated) groups fetch
            # didn't include. "All groups" is still shown rather than the stale id.
            self.set_parameter_value("group_id", "")
            self._set_group_badge(_STALE_GROUP_MESSAGE, variant="warning")
        else:
            self._clear_group_badge()

    # --- asset listing + reconciliation ---------------------------------------------------------

    @staticmethod
    def _asset_label(item: dict[str, Any]) -> str:
        name = item.get("name") or item.get("asset_id")
        return f"{name} · {item.get('asset_type')} · {item.get('status')}"

    def _build_asset_choices(self, items: list[dict[str, Any]]) -> tuple[list[str], dict[str, tuple[str, str]], int]:
        """Labels/lookup for the recognized items, plus how many items were left out.

        ModelArk's asset type is always exactly one of ASSET_KINDS; an item with anything else is
        left out of the dropdown entirely rather than guessed at, and the caller badges the count.
        """
        recognized = [item for item in items if item.get("asset_type") in ASSET_KINDS]
        skipped = len(items) - len(recognized)
        labels, lookup = disambiguate_labels(
            recognized,
            label_fn=self._asset_label,
            id_fn=lambda item: str(item.get("asset_id") or ""),
            extra_fn=lambda item: item["asset_type"],
        )
        return labels, lookup, skipped

    def _apply_fetched_library(self, payload: dict[str, Any], *, clear_selection: bool = False) -> None:
        items = payload.get("items") or []
        self._last_items = items
        choices, lookup, skipped = self._build_asset_choices(items)
        saved_asset_id = "" if clear_selection else (self.get_parameter_value("asset_id") or "")
        current_label = self.get_parameter_value("asset") or _NO_ASSETS_LABEL

        stale = False
        if not saved_asset_id:
            if _NO_ASSETS_LABEL not in lookup:
                choices = [_NO_ASSETS_LABEL, *choices]
                lookup = {_NO_ASSETS_LABEL: _NO_ASSET_VALUE, **lookup}
            default_label = _NO_ASSETS_LABEL
        else:
            matching_label = find_label_by_id(lookup, saved_asset_id)
            if matching_label is not None:
                default_label = matching_label
            else:
                # Not necessarily deleted: it may be filtered out or on a different page.
                stale_label = stale_selection_label(lookup, current_label, saved_asset_id)
                choices = [*choices, stale_label]
                lookup[stale_label] = (saved_asset_id, self.get_parameter_value("asset_kind") or "")
                default_label = stale_label
                stale = True

        self._asset_lookup = lookup
        with self._suspend_refetch():
            self._update_option_choices("asset", choices, default_label)

        asset_id, asset_kind = lookup.get(default_label, _NO_ASSET_VALUE)
        self.set_parameter_value("asset_id", asset_id)
        self.set_parameter_value("asset_kind", asset_kind)

        badge_parts = []
        if stale:
            badge_parts.append(_STALE_SELECTION_MESSAGE)
        if skipped:
            noun = "asset" if skipped == 1 else "assets"
            badge_parts.append(f"{skipped} {noun} with an unrecognized type were skipped.")
        if badge_parts:
            self._set_asset_badge(" ".join(badge_parts), variant="warning")
        else:
            self._clear_asset_badge()

        total = payload.get("total") or 0
        page = payload.get("page") or self.get_parameter_value("page") or 1
        self._page_message.value = f"Page {page} of {_total_pages(payload)} ({total} total)"

        self._update_preview_visibility()
        self._update_output_type()
        item = next((i for i in items if str(i.get("asset_id") or "") == asset_id), None)
        self._update_preview_and_status(item)
        self._update_gallery()
        self._publish_asset_reference()

    # --- preview / status -----------------------------------------------------------------------

    def _update_preview_visibility(self) -> None:
        kind = self.get_parameter_value("asset_kind") or ASSET_KIND_IMAGE
        visible_param = _KIND_TO_PREVIEW_PARAM.get(kind, _KIND_TO_PREVIEW_PARAM[ASSET_KIND_IMAGE])
        for param_name in _KIND_TO_PREVIEW_PARAM.values():
            if param_name == visible_param:
                self.show_parameter_by_name(param_name)
            else:
                self.hide_parameter_by_name(param_name)

    def _update_output_type(self) -> None:
        kind = self.get_parameter_value("asset_kind") or ASSET_KIND_IMAGE
        reference_type = reference_type_name_for_kind(kind)
        self._asset_reference_param.type = reference_type
        self._asset_reference_param.output_type = reference_type

    def _update_preview_and_status(self, item: dict[str, Any] | None) -> None:
        """Show `item`'s preview and status, or clear both when the selection names nothing fetched."""
        kind = self.get_parameter_value("asset_kind") or ASSET_KIND_IMAGE
        preview_param = _KIND_TO_PREVIEW_PARAM.get(kind, _KIND_TO_PREVIEW_PARAM[ASSET_KIND_IMAGE])

        if item is None:
            for param_name in _KIND_TO_PREVIEW_PARAM.values():
                self.set_parameter_value(param_name, None)
            self._status_message.value = "No asset selected."
            return

        self.set_parameter_value(preview_param, item.get("preview_url") or None)
        status = item.get("status") or "Unknown"
        moderation = item.get("moderation_strategy") or ASSET_MODERATION_DEFAULT
        self._status_message.value = f"Status: {status} · Moderation: {moderation}"

    # --- gallery ---------------------------------------------------------------------------------

    @staticmethod
    def _gallery_item(item: dict[str, Any]) -> dict[str, Any]:
        name = item.get("name") or item.get("asset_id")
        status = item.get("status") or "Unknown"
        label = f"{name} · {status}"
        preview_url = item.get("preview_url")
        if not preview_url:
            return {"type": "text", "value": f"{item['asset_type']} · no preview", "label": label}
        return {"type": _KIND_TO_GALLERY_TYPE[item["asset_type"]], "url": preview_url, "label": label}

    def _gallery_assets(self) -> list[dict[str, Any]]:
        """The fetched assets in gallery order: the same ones the Asset dropdown lists."""
        return [item for item in self._last_items if item.get("asset_type") in ASSET_KINDS]

    def _select_from_gallery(self, value: Any) -> None:
        """Route a thumbnail click through the Asset dropdown, so every selection takes one path."""
        indices = value.get("selected_indices") if isinstance(value, dict) else None
        assets = self._gallery_assets()
        if not indices or not 0 <= indices[0] < len(assets):
            # A click on the selected cell clears the widget's highlight; there is no "no asset"
            # pick here, so the dropdown's selection is shown again instead.
            if self._gallery_shows_other_selection(value):
                self._update_gallery()
            return
        asset_id = str(assets[indices[0]].get("asset_id") or "")
        if asset_id == (self.get_parameter_value("asset_id") or ""):
            return
        label = find_label_by_id(self._asset_lookup, asset_id)
        if label is not None:
            self.set_parameter_value("asset", label)

    def _gallery_shows_other_selection(self, value: Any) -> bool:
        shown = value.get("selected_indices") if isinstance(value, dict) else None
        return (shown or []) != self._gallery_selected_indices(self._gallery_assets())

    def _gallery_selected_indices(self, assets: list[dict[str, Any]]) -> list[int]:
        asset_id = self.get_parameter_value("asset_id") or ""
        if not asset_id:
            return []
        return [i for i, item in enumerate(assets) if str(item.get("asset_id") or "") == asset_id]

    def _update_gallery(self) -> None:
        """Show one cell per listed asset on the current page, highlighting the selected one.

        Lists the same assets as the Asset dropdown: an unrecognized type is left out of both.
        """
        recognized = self._gallery_assets()
        selected = self._gallery_selected_indices(recognized)
        current = self.get_parameter_value("gallery") or {}
        self.set_parameter_value(
            "gallery",
            {
                **current,
                "items": [self._gallery_item(item) for item in recognized],
                "selected_indices": selected,
            },
        )

    # --- badges -----------------------------------------------------------------------------------

    def _set_group_badge(
        self, message: str, *, variant: BadgeVariantType = "error", title: str = "ModelArk groups"
    ) -> None:
        group_param = self.get_parameter_by_name("group")
        if group_param is not None:
            group_param.set_badge(variant=variant, title=title, message=message)

    def _clear_group_badge(self) -> None:
        group_param = self.get_parameter_by_name("group")
        if group_param is not None:
            group_param.clear_badge()

    def _set_asset_badge(
        self, message: str, *, variant: BadgeVariantType = "error", title: str = "ModelArk assets"
    ) -> None:
        asset_param = self.get_parameter_by_name("asset")
        if asset_param is not None:
            asset_param.set_badge(variant=variant, title=title, message=message)

    def _clear_asset_badge(self) -> None:
        asset_param = self.get_parameter_by_name("asset")
        if asset_param is not None:
            asset_param.clear_badge()

    # --- delete -----------------------------------------------------------------------------------

    def _selected_asset_name(self) -> str:
        asset_id = self.get_parameter_value("asset_id") or ""
        item = next((i for i in self._last_items if str(i.get("asset_id") or "") == asset_id), None)
        if item is not None:
            return str(item.get("name") or item.get("asset_id") or "this asset")
        return "this asset"

    def _on_delete_clicked(self, _button: Button, _details: ButtonDetailsMessagePayload) -> None:
        if self._delete_armed:
            self._disarm_delete()
            self._perform_delete()
        else:
            self._arm_delete()

    def _arm_delete(self) -> None:
        asset_id = self.get_parameter_value("asset_id") or ""
        if not asset_id:
            return
        self._delete_armed = True
        self._delete_button.label = f'Delete "{self._selected_asset_name()}" permanently? Click again'
        self._delete_button.variant = "destructive"
        if self._group_type_value() == ASSET_GROUP_TYPE_LIVENESS_FACE:
            self.show_message_by_name(_DELETE_REVERIFY_MESSAGE_NAME)

    def _disarm_delete(self) -> None:
        if not self._delete_armed:
            return
        self._delete_armed = False
        self._delete_button.label = _DELETE_BUTTON_LABEL
        self._delete_button.variant = "secondary"
        self.hide_message_by_name(_DELETE_REVERIFY_MESSAGE_NAME)

    def _perform_delete(self) -> None:
        """Delete the selected asset; on success, clear the selection and outputs, then refresh.

        The selection and outputs are cleared unconditionally on success -- even if the refresh
        that follows fails or finds no credentials -- since the deleted asset_id is now known bad
        regardless of whether a fresh listing can be fetched.
        """
        asset_id = self.get_parameter_value("asset_id") or ""
        if not asset_id:
            return
        error = delete_modelark_asset(asset_id, project_name=self._project_name_value())
        if error is not None:
            self._set_asset_badge(error, variant="error", title="Delete failed")
            return

        self.set_parameter_value("asset_id", "")
        self.set_parameter_value("asset_kind", "")
        with self._suspend_refetch():
            self._update_option_choices("asset", [_NO_ASSETS_LABEL], _NO_ASSETS_LABEL)
        self._asset_lookup = {_NO_ASSETS_LABEL: _NO_ASSET_VALUE}
        self._last_items = [i for i in self._last_items if str(i.get("asset_id") or "") != asset_id]
        self._clear_asset_badge()
        self._update_preview_visibility()
        self._update_output_type()
        self._update_preview_and_status(None)
        self._update_gallery()
        self._publish_asset_reference()

        self._refresh_library(clear_selection=True)

    # --- output ---------------------------------------------------------------------------------

    def _build_outputs(self) -> tuple[Any, str]:
        asset_id = self.get_parameter_value("asset_id") or ""
        asset_kind = self.get_parameter_value("asset_kind") or ASSET_KIND_IMAGE
        if not asset_id:
            return None, ""
        return create_registered_provider_asset_reference(asset_id, asset_kind), asset_id

    def _publish_asset_reference(self) -> None:
        ref, asset_id = self._build_outputs()
        self.publish_update_to_parameter("asset_reference", ref)
        self.publish_update_to_parameter("asset_id", asset_id)

    def process(self) -> None:
        ref, asset_id = self._build_outputs()
        self.parameter_output_values["asset_reference"] = ref
        self.parameter_output_values["asset_id"] = asset_id
