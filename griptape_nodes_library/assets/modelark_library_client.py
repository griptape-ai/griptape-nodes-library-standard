"""Shared ModelArk BYOK asset-library HTTP helpers: fetching, label disambiguation, reconcile-by-id.

Both the human-reference asset node (its group picker) and the asset library node (its group
filter and library listing) call the same ``proxy/v2/assets`` routes, authenticated with the
customer's own ModelArk AK/SK (see ``BYTEPLUS_MODELARK_ASSETS``) rather than Griptape's. Every
fetch here returns ``(result, error_message)`` and never raises, so edit-time calls can show a
badge instead of blocking the editor.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any
from urllib.parse import quote, urljoin

import httpx

from griptape_nodes_library.assets import ASSET_PROJECT_DEFAULT
from griptape_nodes_library.proxy.provider_asset_access import (
    missing_proxy_credential_message,
    resolve_proxy_base,
    resolve_proxy_credential,
)
from griptape_nodes_library.proxy.proxy_api_key_providers import BYTEPLUS_MODELARK_ASSETS
from griptape_nodes_library.proxy.proxy_auth_provider_parameter import resolve_auth_info
from griptape_nodes_library.utils.griptape_cloud_headers import build_griptape_cloud_headers

logger = logging.getLogger("griptape_nodes")

__all__ = [
    "MODELARK_FETCH_TIMEOUT_SECONDS",
    "delete_modelark_asset",
    "disambiguate_labels",
    "fetch_modelark_groups",
    "fetch_modelark_library",
    "find_label_by_id",
    "resolve_picked_label",
    "stale_selection_label",
]

MODELARK_FETCH_TIMEOUT_SECONDS = 30.0
# Trailing characters of an id used to disambiguate two items that share a display label.
_DISAMBIGUATION_ID_CHARS = 5


def _modelark_headers() -> dict[str, str] | str:
    """Resolve the customer's ModelArk auth and build the Griptape Cloud headers to send it with.

    Returns the complete header dict (including ``X-GTC-PROXY-AUTH-INFO``) on success, or a
    user-facing error message on failure (a missing secret or a missing Griptape Cloud credential).
    """
    try:
        auth_info = resolve_auth_info(BYTEPLUS_MODELARK_ASSETS)
    except Exception as e:  # noqa: BLE001 - surfaced as a badge, not raised
        return str(e)

    credential = resolve_proxy_credential()
    if not credential.value:
        return missing_proxy_credential_message(credential, attempted="reach the ModelArk asset API")

    headers = build_griptape_cloud_headers(credential.value, attribution=False)
    headers["X-GTC-PROXY-AUTH-INFO"] = auth_info
    return headers


def _error_message(response: httpx.Response, prefix: str) -> str:
    """``<prefix>: <cloud's error text>``, or the HTTP status line when the body has none."""
    body: Any = None
    try:
        body = response.json()
    except Exception:  # noqa: BLE001 - no JSON body; fall back to the status line below
        body = None
    if isinstance(body, dict) and isinstance(body.get("error"), str) and body["error"]:
        return f"{prefix}: {body['error']}"
    return f"{prefix}: HTTP {response.status_code} {response.reason_phrase}"


def fetch_modelark_groups(
    *, project_name: str = ASSET_PROJECT_DEFAULT, group_type: str | None = None
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """GET proxy/v2/assets/groups in the customer's ModelArk account; never raises.

    `project_name` is required by the cloud route; an empty value is a 400.

    Returns ``(items, None)`` on success or ``(None, message)`` on any failure.
    """
    headers = _modelark_headers()
    if isinstance(headers, str):
        return None, headers

    url = urljoin(resolve_proxy_base(), "assets/groups")
    params: dict[str, str] = {"project_name": project_name}
    if group_type:
        params["group_type"] = group_type
    try:
        response = httpx.get(url, headers=headers, params=params, timeout=MODELARK_FETCH_TIMEOUT_SECONDS)
    except Exception as e:  # noqa: BLE001 - surfaced as a badge, not raised
        return None, f"Could not list ModelArk asset groups: {e}"
    if response.is_error:
        return None, _error_message(response, "Could not list ModelArk asset groups")

    try:
        data = response.json()
    except ValueError:
        return None, "Could not list ModelArk asset groups: the response was not JSON."
    items = data.get("items") if isinstance(data, dict) else None
    return items or [], None


def fetch_modelark_library(
    *,
    project_name: str = ASSET_PROJECT_DEFAULT,
    group_type: str,
    group_id: str | None = None,
    status: str | None = None,
    name: str | None = None,
    page: int = 1,
) -> tuple[dict[str, Any] | None, str | None]:
    """GET proxy/v2/assets/library in the customer's ModelArk account; never raises.

    `project_name` is required by the cloud route; an empty value is a 400.

    Returns ``(response_body, None)`` on success or ``(None, message)`` on any failure.
    ``response_body`` is the parsed ``{"items", "total", "page", "page_size"}`` payload.
    """
    headers = _modelark_headers()
    if isinstance(headers, str):
        return None, headers

    url = urljoin(resolve_proxy_base(), "assets/library")
    params: dict[str, str | int] = {"project_name": project_name, "group_type": group_type, "page": page}
    if group_id:
        params["group_id"] = group_id
    if status:
        params["status"] = status
    if name:
        params["name"] = name
    try:
        response = httpx.get(url, headers=headers, params=params, timeout=MODELARK_FETCH_TIMEOUT_SECONDS)
    except Exception as e:  # noqa: BLE001 - surfaced as a badge, not raised
        return None, f"Could not list ModelArk assets: {e}"
    if response.is_error:
        return None, _error_message(response, "Could not list ModelArk assets")

    try:
        data = response.json()
    except ValueError:
        return None, "Could not list ModelArk assets: the response was not JSON."
    return (data if isinstance(data, dict) else {}), None


def delete_modelark_asset(asset_id: str, *, project_name: str = ASSET_PROJECT_DEFAULT) -> str | None:
    """DELETE proxy/v2/assets/library/<asset_id> in the customer's ModelArk account; never raises.

    `project_name` is required by the cloud route; an empty value is a 400.

    Returns a user-facing error message on failure, or ``None`` on success. The cloud answers 204
    for an asset that was already gone, so any non-success status (a 404 included) is the route
    itself failing and is reported as an error rather than treated as a successful delete.
    """
    headers = _modelark_headers()
    if isinstance(headers, str):
        return headers

    url = urljoin(resolve_proxy_base(), f"assets/library/{quote(asset_id, safe='')}")
    try:
        response = httpx.delete(
            url, headers=headers, params={"project_name": project_name}, timeout=MODELARK_FETCH_TIMEOUT_SECONDS
        )
    except Exception as e:  # noqa: BLE001 - surfaced as a badge, not raised
        return f"Could not delete the ModelArk asset: {e}"
    if response.is_error:
        return _error_message(response, "Could not delete the ModelArk asset")
    return None


def disambiguate_labels(
    items: list[dict[str, Any]],
    *,
    label_fn: Callable[[dict[str, Any]], str],
    id_fn: Callable[[dict[str, Any]], str],
    extra_fn: Callable[[dict[str, Any]], str],
) -> tuple[list[str], dict[str, tuple[str, str]]]:
    """Label each item with ``label_fn``, suffixing an id's tail onto any label two items share.

    Returns ``(labels, lookup)`` -- ``labels`` in ``items`` order, and ``lookup`` mapping each
    label to ``(id_fn(item), extra_fn(item))``. A label shared by two items gets a short id suffix
    on *both* entries, so the map never collides and which one looks "plain" never depends on
    fetch order.
    """
    base_labels = [label_fn(item) for item in items]
    counts: dict[str, int] = {}
    for label in base_labels:
        counts[label] = counts.get(label, 0) + 1

    labels: list[str] = []
    lookup: dict[str, tuple[str, str]] = {}
    for item, base_label in zip(items, base_labels, strict=True):
        item_id = id_fn(item)
        extra = extra_fn(item)
        label = base_label if counts[base_label] == 1 else f"{base_label} (…{item_id[-_DISAMBIGUATION_ID_CHARS:]})"
        labels.append(label)
        lookup[label] = (item_id, extra)
    return labels, lookup


def stale_selection_label(lookup: dict[str, tuple[str, str]], label: str, item_id: str) -> str:
    """The label to list a saved selection under when the fetched `lookup` does not include it.

    `label` as saved, unless a fetched item already uses it: then the saved id is appended, so
    the stale entry never replaces that item's and both stay selectable.
    """
    return f"{label} ({item_id})" if label in lookup else label


def find_label_by_id(lookup: dict[str, tuple[str, str]], target_id: str) -> str | None:
    """The label in `lookup` whose id (the lookup value's first element) equals `target_id`."""
    return next((label for label, (item_id, _extra) in lookup.items() if item_id == target_id), None)


def resolve_picked_label(
    lookup: dict[str, tuple[str, str]],
    label: str,
    *,
    previous_label: str | None,
    current: tuple[str, str],
) -> tuple[str, str] | None:
    """Resolve a freshly picked dropdown label against the in-memory ``lookup``.

    ``lookup`` is rebuilt only by a fetch, so right after a workflow reopens -- before any
    refresh -- it holds only the sentinel choice, not the label a saved selection was showing.
    Falling back to ``current`` for *any* unrecognized label would silently keep whatever id
    ``current`` names even though the newly picked label may name something else entirely.

    Returns the matching ``(id, extra)`` when ``label`` is a known choice in ``lookup``, or
    ``current`` unchanged when ``label`` equals ``previous_label`` (nothing was actually picked).
    Returns ``None`` for any other unrecognized label, so the caller clears its selection instead
    of guessing.
    """
    if label in lookup:
        return lookup[label]
    if previous_label is not None and label == previous_label:
        return current
    return None
