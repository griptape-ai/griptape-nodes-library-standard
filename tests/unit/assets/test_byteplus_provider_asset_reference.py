"""Tests for the three provider-asset reference variants and their accessors.

All three (plain, BYOK, registered) share the same per-kind classes and must pass the same
sentinel/kind detection regardless of variant or whether the reference arrives as a live
instance or a dict (post round-trip through to_dict()/JSON).
"""

from __future__ import annotations

from typing import Any

import pytest

from griptape_nodes_library.assets.byteplus_provider_asset_reference import (
    ASSET_GROUP_TYPE_AIGC,
    ASSET_GROUP_TYPE_LIVENESS_FACE,
    ASSET_KIND_IMAGE,
    ASSET_MODERATION_DEFAULT,
    ASSET_MODERATION_SKIP,
    ASSET_PROJECT_DEFAULT,
    create_byok_provider_asset_reference,
    create_provider_asset_reference,
    create_registered_provider_asset_reference,
    get_provider_asset_byok,
    get_provider_asset_group,
    get_provider_asset_kind,
    get_provider_asset_moderation,
    get_provider_asset_name,
    get_provider_asset_project,
    get_provider_asset_value,
    get_registered_asset_id,
    is_provider_asset_reference,
)


def as_dict(ref: Any) -> dict[str, Any]:
    """Round-trip a reference through to_dict(), the shape it takes over the wire."""
    return ref.to_dict()


class TestPlainVariant:
    def test_defaults_are_griptape_account(self) -> None:
        ref = create_provider_asset_reference(value="https://example.com/a.png", asset_kind=ASSET_KIND_IMAGE)

        assert is_provider_asset_reference(ref)
        assert get_provider_asset_kind(ref) == ASSET_KIND_IMAGE
        assert get_provider_asset_byok(ref) is False
        assert get_provider_asset_group(ref) == (None, ASSET_GROUP_TYPE_AIGC)
        assert get_provider_asset_moderation(ref) == ASSET_MODERATION_DEFAULT
        assert get_provider_asset_project(ref) == ASSET_PROJECT_DEFAULT
        assert get_registered_asset_id(ref) is None

    def test_survives_dict_round_trip(self) -> None:
        ref = create_provider_asset_reference(value="https://example.com/a.png", asset_kind=ASSET_KIND_IMAGE)
        serialized = as_dict(ref)

        assert is_provider_asset_reference(serialized)
        assert get_provider_asset_kind(serialized) == ASSET_KIND_IMAGE
        assert get_provider_asset_value(serialized) == "https://example.com/a.png"
        assert get_provider_asset_byok(serialized) is False


class TestByokVariant:
    def test_carries_group_name_moderation_project(self) -> None:
        ref = create_byok_provider_asset_reference(
            value="https://example.com/face.png",
            asset_kind=ASSET_KIND_IMAGE,
            group_id="grp_123",
            group_type=ASSET_GROUP_TYPE_LIVENESS_FACE,
            asset_name="Alice",
            moderation=ASSET_MODERATION_SKIP,
            project_name="custom",
        )

        assert is_provider_asset_reference(ref)
        assert get_provider_asset_kind(ref) == ASSET_KIND_IMAGE
        assert get_provider_asset_byok(ref) is True
        assert get_provider_asset_group(ref) == ("grp_123", ASSET_GROUP_TYPE_LIVENESS_FACE)
        assert get_provider_asset_name(ref) == "Alice"
        assert get_provider_asset_moderation(ref) == ASSET_MODERATION_SKIP
        assert get_provider_asset_project(ref) == "custom"

    def test_defaults_are_sentinel_group_and_default_moderation(self) -> None:
        ref = create_byok_provider_asset_reference(value="https://example.com/a.png", asset_kind=ASSET_KIND_IMAGE)

        assert get_provider_asset_group(ref) == (None, ASSET_GROUP_TYPE_AIGC)
        assert get_provider_asset_moderation(ref) == ASSET_MODERATION_DEFAULT
        assert get_provider_asset_project(ref) == ASSET_PROJECT_DEFAULT

    def test_survives_dict_round_trip(self) -> None:
        ref = create_byok_provider_asset_reference(
            value="https://example.com/face.png",
            asset_kind=ASSET_KIND_IMAGE,
            group_id="grp_123",
            group_type=ASSET_GROUP_TYPE_LIVENESS_FACE,
            asset_name="Alice",
            moderation=ASSET_MODERATION_SKIP,
            project_name="custom",
        )
        serialized = as_dict(ref)

        assert is_provider_asset_reference(serialized)
        assert get_provider_asset_byok(serialized) is True
        assert get_provider_asset_group(serialized) == ("grp_123", ASSET_GROUP_TYPE_LIVENESS_FACE)
        assert get_provider_asset_name(serialized) == "Alice"
        assert get_provider_asset_moderation(serialized) == ASSET_MODERATION_SKIP
        assert get_provider_asset_project(serialized) == "custom"


class TestRegisteredVariant:
    def test_carries_the_existing_asset_id_as_an_asset_url(self) -> None:
        ref = create_registered_provider_asset_reference(asset_id="asset_abc", asset_kind=ASSET_KIND_IMAGE)

        assert is_provider_asset_reference(ref)
        assert get_provider_asset_kind(ref) == ASSET_KIND_IMAGE
        assert get_registered_asset_id(ref) == "asset_abc"
        assert get_provider_asset_value(ref) == "asset://asset_abc"
        assert get_provider_asset_byok(ref) is True

    def test_survives_dict_round_trip(self) -> None:
        ref = create_registered_provider_asset_reference(asset_id="asset_abc", asset_kind=ASSET_KIND_IMAGE)
        serialized = as_dict(ref)

        assert is_provider_asset_reference(serialized)
        assert get_registered_asset_id(serialized) == "asset_abc"
        assert get_provider_asset_value(serialized) == "asset://asset_abc"


@pytest.mark.parametrize(
    "ref",
    [
        create_provider_asset_reference(value="https://example.com/a.png", asset_kind=ASSET_KIND_IMAGE),
        create_byok_provider_asset_reference(value="https://example.com/a.png", asset_kind=ASSET_KIND_IMAGE),
        create_registered_provider_asset_reference(asset_id="asset_abc", asset_kind=ASSET_KIND_IMAGE),
    ],
    ids=["plain", "byok", "registered"],
)
def test_every_variant_is_a_provider_asset_reference(ref: Any) -> None:
    assert is_provider_asset_reference(ref)
    assert is_provider_asset_reference(as_dict(ref))
    assert get_provider_asset_kind(ref) == ASSET_KIND_IMAGE
