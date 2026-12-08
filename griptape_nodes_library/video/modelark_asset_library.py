from __future__ import annotations

import logging
from typing import Any

from griptape_nodes.exe_types.core_types import BadgeVariantType, Parameter, ParameterMessage, ParameterMode
from griptape_nodes.exe_types.node_types import DataNode
from griptape_nodes.exe_types.param_types.parameter_audio import ParameterAudio
from griptape_nodes.exe_types.param_types.parameter_button import ParameterButton
from griptape_nodes.exe_types.param_types.parameter_image import ParameterImage
from griptape_nodes.exe_types.param_types.parameter_int import ParameterInt
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.exe_types.param_types.parameter_video import ParameterVideo
from griptape_nodes.traits.button import Button, ButtonDetailsMessagePayload
from griptape_nodes.traits.options import Options

from griptape_nodes_library.assets import (
    ASSET_GROUP_TYPE_AIGC,
    ASSET_GROUP_TYPE_LIVENESS_FACE,
    ASSET_KIND_AUDIO,
    ASSET_KIND_IMAGE,
    ASSET_KIND_VIDEO,
    ASSET_KINDS,
    ASSET_MODERATION_DEFAULT,
    create_registered_provider_asset_reference,
    reference_type_name_for_kind,
)
from griptape_nodes_library.assets.modelark_library_client import (
    delete_modelark_asset,
    disambiguate_labels,
    fetch_modelark_groups,
    fetch_modelark_library,
    find_label_by_id,
)
from griptape_nodes_library.proxy.proxy_api_key_providers import BYTEPLUS_MODELARK_ASSETS
from griptape_nodes_library.utils.secret_utils import get_secret

logger = logging.getLogger("griptape_nodes")

__all__ = ["ModelArkAssetLibrary"]

# asset_kind -> the preview param that shows media of that kind.
_KIND_TO_PREVIEW_PARAM: dict[str, str] = {
    ASSET_KIND_IMAGE: "preview_image",
    ASSET_KIND_VIDEO: "preview_video",
    ASSET_KIND_AUDIO: "preview_audio",
}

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

_NO_ASSETS_LABEL = "No assets found"
_NO_ASSET_VALUE = ("", ASSET_KIND_IMAGE)

_CREDENTIALS_MESSAGE_NAME = "credentials_message"
_PAGE_MESSAGE_NAME = "page_message"
_STATUS_MESSAGE_NAME = "status_message"
_DELETE_REVERIFY_MESSAGE_NAME = "delete_reverify_message"

_DELETE_BUTTON_LABEL = "Delete Asset"


def _normalize_asset_kind(raw: str | None) -> str:
    """Match `raw` to one of ASSET_KINDS case-insensitively; Image if it names none of them."""
    for kind in ASSET_KINDS:
        if raw and raw.lower() == kind.lower():
            return kind
    return ASSET_KIND_IMAGE


class ModelArkAssetLibrary(DataNode):
    """Browse, preview, and reuse private assets already registered in your own ModelArk account.

    This node only works with your own ModelArk account (BytePlus access key + secret key in
    Settings → Secrets); it has no Griptape-account mode, because the Griptape account holds no
    browsable asset library. Without those secrets set, it shows a badge linking to Settings and
    lists nothing.

    Filter by group type (virtual-portrait vs. real-person groups), a specific group, status, and
    name, then pick an asset from the results. Connect the output into a Seedance reference input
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

        self._add_credentials_message()
        self._add_filter_parameters()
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
                tooltip="Filter assets by name. Applies when you click Refresh, not as you type.",
                allowed_modes={ParameterMode.PROPERTY},
                ui_options={"display_name": "Name"},
            )
        )
        self.add_node_element(
            ParameterButton(
                name="refresh",
                label="Refresh",
                icon="refresh-cw",
                on_click=self._on_refresh_clicked,
            )
        )
        self.add_parameter(
            ParameterInt(
                name="page",
                default_value=1,
                tooltip="The page of results to show",
                allowed_modes={ParameterMode.PROPERTY},
                ui_options={"display_name": "Page"},
            )
        )
        self._page_message = ParameterMessage(
            name=_PAGE_MESSAGE_NAME,
            variant="info",
            title="Page",
            value="Click Refresh to list assets.",
        )
        self.add_node_element(self._page_message)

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
            value="Click Refresh to list assets.",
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

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        # Delete is only ever clicked, never set via after_value_set, so any arrival here is a
        # filter/selection change -- the Delete confirmation must not outlive it.
        self._disarm_delete()

        if parameter.name == "group_type":
            self.set_parameter_value("group_id", "")
            self._update_option_choices("group", [_ALL_GROUPS_LABEL], _ALL_GROUPS_LABEL)
            self._group_lookup = {_ALL_GROUPS_LABEL: _ALL_GROUPS_VALUE}
            self._refresh()
        elif parameter.name == "group":
            group_id, _group_type = self._group_lookup.get(value, (self.get_parameter_value("group_id") or "", ""))
            self.set_parameter_value("group_id", group_id)
            self._refresh_library()
        elif parameter.name in ("status", "page"):
            self._refresh_library()
        elif parameter.name == "asset":
            self._select_asset(value)

        return super().after_value_set(parameter, value)

    def _select_asset(self, label: str) -> None:
        """Apply an already-fetched asset choice: update hidden ids, preview, and the output."""
        fallback = (self.get_parameter_value("asset_id") or "", ASSET_KIND_IMAGE)
        asset_id, asset_kind = self._asset_lookup.get(label, fallback)
        self.set_parameter_value("asset_id", asset_id)
        self.set_parameter_value("asset_kind", asset_kind)
        self._update_preview_visibility()
        self._update_output_type()
        item = next((i for i in self._last_items if str(i.get("asset_id") or "") == asset_id), None)
        self._update_preview_and_status(item)
        self._publish_asset_reference()

    def _group_type_value(self) -> str:
        label = self.get_parameter_value("group_type") or _GROUP_TYPE_CHOICES[0]
        return _GROUP_TYPE_LABEL_TO_VALUE.get(label, ASSET_GROUP_TYPE_AIGC)

    # --- credentials ---------------------------------------------------------------------------

    def _has_credentials(self) -> bool:
        return all(
            bool((get_secret(name, error_on_missing=False) or "").strip())
            for name in BYTEPLUS_MODELARK_ASSETS.secret_names
        )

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
        items, error = fetch_modelark_groups(group_type=self._group_type_value())
        if error is not None:
            self._set_group_badge(error, variant="warning")
            return
        self._apply_fetched_groups(items or [])

    def _refresh_library(self) -> None:
        if not self._has_credentials():
            return
        status = self.get_parameter_value("status") or _STATUS_DEFAULT
        payload, error = fetch_modelark_library(
            group_type=self._group_type_value(),
            group_id=self.get_parameter_value("group_id") or None,
            status=None if status == _STATUS_ALL else status,
            name=self.get_parameter_value("name") or None,
            page=self.get_parameter_value("page") or 1,
        )
        if error is not None:
            self._set_asset_badge(error, variant="warning")
            return
        self._apply_fetched_library(payload or {})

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
        if saved_group_id:
            default_label = find_label_by_id(lookup, saved_group_id) or _ALL_GROUPS_LABEL
        if saved_group_id and default_label == _ALL_GROUPS_LABEL:
            # The saved group is gone (deleted or renamed out of this group type): fall back to
            # "All groups" rather than keeping a stale, unresolvable id.
            self.set_parameter_value("group_id", "")

        self._group_lookup = lookup
        self._update_option_choices("group", choices, default_label)
        self._clear_group_badge()

    # --- asset listing + reconciliation ---------------------------------------------------------

    @staticmethod
    def _asset_label(item: dict[str, Any]) -> str:
        name = item.get("name") or item.get("asset_id")
        return f"{name} · {item.get('asset_type')} · {item.get('status')}"

    def _build_asset_choices(self, items: list[dict[str, Any]]) -> tuple[list[str], dict[str, tuple[str, str]]]:
        labels, lookup = disambiguate_labels(
            items,
            label_fn=self._asset_label,
            id_fn=lambda item: str(item.get("asset_id") or ""),
            extra_fn=lambda item: _normalize_asset_kind(item.get("asset_type")),
        )
        if not labels:
            return [_NO_ASSETS_LABEL], {_NO_ASSETS_LABEL: _NO_ASSET_VALUE}
        return labels, lookup

    def _apply_fetched_library(self, payload: dict[str, Any]) -> None:
        items = payload.get("items") or []
        self._last_items = items
        choices, lookup = self._build_asset_choices(items)
        saved_asset_id = self.get_parameter_value("asset_id") or ""
        current_label = self.get_parameter_value("asset") or _NO_ASSETS_LABEL

        if not saved_asset_id:
            default_label = choices[0]
            self._clear_asset_badge()
        else:
            matching_label = find_label_by_id(lookup, saved_asset_id)
            if matching_label is not None:
                default_label = matching_label
                self._clear_asset_badge()
            else:
                choices = [*choices, current_label]
                lookup[current_label] = (saved_asset_id, self.get_parameter_value("asset_kind") or ASSET_KIND_IMAGE)
                default_label = current_label
                self._set_asset_badge("This asset no longer exists in your ModelArk account.")

        self._asset_lookup = lookup
        self._update_option_choices("asset", choices, default_label)

        asset_id, asset_kind = lookup.get(default_label, _NO_ASSET_VALUE)
        self.set_parameter_value("asset_id", asset_id)
        self.set_parameter_value("asset_kind", asset_kind)

        total = payload.get("total") or 0
        page = payload.get("page") or self.get_parameter_value("page") or 1
        page_size = payload.get("page_size") or 1
        total_pages = max(1, -(-total // page_size)) if page_size else 1
        self._page_message.value = f"Page {page} of {total_pages} ({total} total)"

        self._update_preview_visibility()
        self._update_output_type()
        item = next((i for i in items if str(i.get("asset_id") or "") == asset_id), None)
        self._update_preview_and_status(item)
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
        """Delete the selected asset; on success, clear the selection and refresh the listing."""
        asset_id = self.get_parameter_value("asset_id") or ""
        if not asset_id:
            return
        error = delete_modelark_asset(asset_id)
        if error is not None:
            self._set_asset_badge(error, variant="error", title="Delete failed")
            return
        self.set_parameter_value("asset_id", "")
        self._refresh_library()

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
