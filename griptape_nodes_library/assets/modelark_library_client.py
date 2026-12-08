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
from urllib.parse import urljoin

import httpx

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
]

MODELARK_FETCH_TIMEOUT_SECONDS = 30.0
# Trailing characters of an id used to disambiguate two items that share a display label.
_DISAMBIGUATION_ID_CHARS = 5


def _modelark_headers() -> tuple[dict[str, str], str] | str:
    """Resolve the customer's ModelArk auth and the Griptape Cloud headers to send it with.

    Returns ``(headers, auth_info)`` on success, or a user-facing error message on failure
    (a missing secret or a missing Griptape Cloud credential).
    """
    try:
        auth_info = resolve_auth_info(BYTEPLUS_MODELARK_ASSETS)
    except Exception as e:  # noqa: BLE001 - surfaced as a badge, not raised
        return str(e)

    credential = resolve_proxy_credential()
    if not credential.value:
        return missing_proxy_credential_message(credential, attempted="reach the ModelArk asset API")

    headers = build_griptape_cloud_headers(credential.value, attribution=False)
    return headers, auth_info


def fetch_modelark_groups(*, group_type: str | None = None) -> tuple[list[dict[str, Any]] | None, str | None]:
    """GET proxy/v2/assets/groups in the customer's ModelArk account; never raises.

    Returns ``(items, None)`` on success or ``(None, message)`` on any failure.
    """
    resolved = _modelark_headers()
    if isinstance(resolved, str):
        return None, resolved
    headers, auth_info = resolved
    headers["X-GTC-PROXY-AUTH-INFO"] = auth_info

    url = urljoin(resolve_proxy_base(), "assets/groups")
    params = {"group_type": group_type} if group_type else None
    try:
        response = httpx.get(url, headers=headers, params=params, timeout=MODELARK_FETCH_TIMEOUT_SECONDS)
        response.raise_for_status()
        data = response.json()
    except Exception as e:  # noqa: BLE001 - surfaced as a badge, not raised
        return None, f"Could not list ModelArk asset groups: {e}"

    items = data.get("items") if isinstance(data, dict) else None
    return items or [], None


def fetch_modelark_library(
    *,
    group_type: str,
    group_id: str | None = None,
    status: str | None = None,
    name: str | None = None,
    page: int = 1,
) -> tuple[dict[str, Any] | None, str | None]:
    """GET proxy/v2/assets/library in the customer's ModelArk account; never raises.

    Returns ``(response_body, None)`` on success or ``(None, message)`` on any failure.
    ``response_body`` is the parsed ``{"items", "total", "page", "page_size"}`` payload.
    """
    resolved = _modelark_headers()
    if isinstance(resolved, str):
        return None, resolved
    headers, auth_info = resolved
    headers["X-GTC-PROXY-AUTH-INFO"] = auth_info

    url = urljoin(resolve_proxy_base(), "assets/library")
    params: dict[str, str | int] = {"group_type": group_type, "page": page}
    if group_id:
        params["group_id"] = group_id
    if status:
        params["status"] = status
    if name:
        params["name"] = name
    try:
        response = httpx.get(url, headers=headers, params=params, timeout=MODELARK_FETCH_TIMEOUT_SECONDS)
        response.raise_for_status()
        data = response.json()
    except Exception as e:  # noqa: BLE001 - surfaced as a badge, not raised
        return None, f"Could not list ModelArk assets: {e}"

    return (data if isinstance(data, dict) else {}), None


def delete_modelark_asset(asset_id: str) -> str | None:
    """DELETE proxy/v2/assets/library/<asset_id> in the customer's ModelArk account; never raises.

    Returns a user-facing error message on failure, or ``None`` on success (including a 404,
    which the contract treats as already-deleted).
    """
    resolved = _modelark_headers()
    if isinstance(resolved, str):
        return resolved
    headers, auth_info = resolved
    headers["X-GTC-PROXY-AUTH-INFO"] = auth_info

    url = urljoin(resolve_proxy_base(), f"assets/library/{asset_id}")
    try:
        response = httpx.delete(url, headers=headers, timeout=MODELARK_FETCH_TIMEOUT_SECONDS)
        if response.status_code != httpx.codes.NOT_FOUND:
            response.raise_for_status()
    except Exception as e:  # noqa: BLE001 - surfaced as a badge, not raised
        return f"Could not delete the ModelArk asset: {e}"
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


def find_label_by_id(lookup: dict[str, tuple[str, str]], target_id: str) -> str | None:
    """The label in `lookup` whose id (the lookup value's first element) equals `target_id`."""
    return next((label for label, (item_id, _extra) in lookup.items() if item_id == target_id), None)
