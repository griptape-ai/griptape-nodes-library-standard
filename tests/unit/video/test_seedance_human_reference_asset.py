from __future__ import annotations

from typing import Any

import pytest

import griptape_nodes_library.video.seedance_human_reference_asset as asset_module
from griptape_nodes_library.assets import get_provider_asset_byok, get_provider_asset_group
from griptape_nodes_library.proxy.provider_asset_access import ProviderAssetAccess, ProviderAssetAccessOutcome
from griptape_nodes_library.video.seedance_human_reference_asset import SeedanceHumanReferenceAsset


@pytest.fixture
def granted(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Stub the access probe to GRANTED and count how many times it is called."""
    calls = {"n": 0}

    def _probe() -> ProviderAssetAccess:
        calls["n"] += 1
        return ProviderAssetAccess(outcome=ProviderAssetAccessOutcome.GRANTED, detail="ok")

    monkeypatch.setattr(asset_module, "check_provider_asset_access", _probe)
    return calls


def test_access_not_probed_during_construction(granted: dict[str, int]) -> None:
    node = SeedanceHumanReferenceAsset(name="HRA")
    assert granted["n"] == 0, "construction must not perform the access probe (no network I/O on load)"
    assert node._access is None
    assert node._access_probed is False


def test_access_probed_lazily_on_first_interaction_then_cached(granted: dict[str, int]) -> None:
    node = SeedanceHumanReferenceAsset(name="HRA")

    node.set_parameter_value("asset_kind", "Image")
    assert granted["n"] == 1, "first interaction should probe access once"

    node.set_parameter_value("asset_kind", "Video")
    assert granted["n"] == 1, "subsequent interactions should use the cached result"


def test_validate_before_run_blocks_on_denied(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        asset_module,
        "check_provider_asset_access",
        lambda: ProviderAssetAccess(outcome=ProviderAssetAccessOutcome.DENIED, detail="request access from Foundry"),
    )
    node = SeedanceHumanReferenceAsset(name="HRA")

    exceptions = node.validate_before_node_run()
    assert exceptions, "a denied org must block the run"
    assert "request access from Foundry" in str(exceptions[0])


@pytest.mark.parametrize(
    "outcome",
    [ProviderAssetAccessOutcome.GRANTED, ProviderAssetAccessOutcome.INDETERMINATE],
)
def test_validate_before_run_does_not_block_unless_denied(
    monkeypatch: pytest.MonkeyPatch, outcome: ProviderAssetAccessOutcome
) -> None:
    monkeypatch.setattr(
        asset_module,
        "check_provider_asset_access",
        lambda: ProviderAssetAccess(outcome=outcome, detail="..."),
    )
    node = SeedanceHumanReferenceAsset(name="HRA")
    assert node.validate_before_node_run() is None


@pytest.fixture
def no_group_fetch(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Stub the groups fetch (not the network call itself) and count how many times it runs."""
    calls = {"n": 0}

    def _refresh_groups(_self: SeedanceHumanReferenceAsset) -> None:
        calls["n"] += 1

    monkeypatch.setattr(asset_module.SeedanceHumanReferenceAsset, "_refresh_groups", _refresh_groups)
    return calls


class TestByokToggleOff:
    """With the toggle off, the node's params and behaviour must be unchanged from before BYOK."""

    def test_byok_params_are_hidden_by_default(self, granted: dict[str, int]) -> None:
        node = SeedanceHumanReferenceAsset(name="HRA")
        for param_name in ("group", "name", "moderation", "verify_real_person"):
            param = node.get_parameter_by_name(param_name)
            assert param is not None
            assert param.ui_options.get("hide") is True

    def test_built_reference_is_the_plain_griptape_account_variant(self, granted: dict[str, int]) -> None:
        node = SeedanceHumanReferenceAsset(name="HRA")
        node.set_parameter_value("image", "https://example.com/a.png")

        ref = node._build_asset_reference()
        assert ref is not None
        assert get_provider_asset_byok(ref) is False
        assert get_provider_asset_group(ref) == (None, "AIGC")


class TestByokGroupFetchTiming:
    """Groups are fetched only on a real toggle-on and the Refresh button -- never on load."""

    def test_construction_never_fetches(self, granted: dict[str, int], no_group_fetch: dict[str, int]) -> None:
        SeedanceHumanReferenceAsset(name="HRA")
        assert no_group_fetch["n"] == 0

    def test_toggle_on_fetches_once(self, granted: dict[str, int], no_group_fetch: dict[str, int]) -> None:
        node = SeedanceHumanReferenceAsset(name="HRA")

        node.set_parameter_value("api_key_provider", value=True)
        assert no_group_fetch["n"] == 1

        for param_name in ("group", "name", "moderation", "verify_real_person"):
            param = node.get_parameter_by_name(param_name)
            assert param is not None
            assert not param.ui_options.get("hide")

    def test_replaying_an_already_on_value_does_not_refetch(
        self, granted: dict[str, int], no_group_fetch: dict[str, int]
    ) -> None:
        node = SeedanceHumanReferenceAsset(name="HRA")
        node.set_parameter_value("api_key_provider", value=True)
        assert no_group_fetch["n"] == 1

        node.set_parameter_value("api_key_provider", value=True)
        assert no_group_fetch["n"] == 1, "re-asserting the same value must not re-fetch"

    def test_toggling_off_then_on_again_fetches_again(
        self, granted: dict[str, int], no_group_fetch: dict[str, int]
    ) -> None:
        node = SeedanceHumanReferenceAsset(name="HRA")
        node.set_parameter_value("api_key_provider", value=True)
        node.set_parameter_value("api_key_provider", value=False)
        node.set_parameter_value("api_key_provider", value=True)
        assert no_group_fetch["n"] == 2

    def test_loading_a_saved_workflow_with_the_toggle_on_makes_no_network_call(
        self, granted: dict[str, int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A saved node whose toggle was already on must not re-fetch when the engine replays it.

        Construction restores `_byok_toggle_value` from node metadata (persisted with the node),
        so the replay below is a same-value re-assertion, not a transition -- see __init__ and
        after_value_set's `turned_on` check.
        """

        def _fail_if_called(*_args: Any, **_kwargs: Any) -> None:
            pytest.fail("loading a saved workflow with the toggle on must not touch the network")

        monkeypatch.setattr(asset_module, "resolve_auth_info", _fail_if_called)
        monkeypatch.setattr(asset_module, "resolve_proxy_credential", _fail_if_called)
        monkeypatch.setattr(asset_module.httpx, "AsyncClient", _fail_if_called)

        node = SeedanceHumanReferenceAsset(name="HRA", metadata={"_byok_toggle_value": True})
        assert node._byok_toggle_value is True

        # The engine replays the saved parameter value when loading the workflow.
        node.set_parameter_value("api_key_provider", value=True)

        param = node.get_parameter_by_name("group")
        assert param is not None
        assert not param.ui_options.get("hide"), "visibility must already reflect the saved toggle at construction"


class TestByokGroupReconciliation:
    """Refresh matches the saved selection by group_id, not by label, and never silently resets it."""

    @staticmethod
    def _toggled_on(granted: dict[str, int], no_group_fetch: dict[str, int]) -> SeedanceHumanReferenceAsset:  # noqa: ARG004
        node = SeedanceHumanReferenceAsset(name="HRA")
        node.set_parameter_value("api_key_provider", value=True)
        return node

    def test_default_selection_is_the_sentinel(self, granted: dict[str, int], no_group_fetch: dict[str, int]) -> None:
        node = self._toggled_on(granted, no_group_fetch)
        assert node.get_parameter_value("group") == "New virtual portrait group"
        assert node.get_parameter_value("group_id") == ""
        assert node.get_parameter_value("group_type") == "AIGC"

    def test_renamed_group_is_matched_by_id_and_relabeled(
        self, granted: dict[str, int], no_group_fetch: dict[str, int]
    ) -> None:
        node = self._toggled_on(granted, no_group_fetch)
        # A Refresh lists the group, then the user picks it from the dropdown.
        node._apply_fetched_groups([{"group_id": "grp_1", "name": "Alice", "group_type": "LivenessFace"}])
        node.set_parameter_value("group", "Real person: Alice")
        assert node.get_parameter_value("group_id") == "grp_1"

        # The group was renamed on ModelArk between refreshes.
        node._apply_fetched_groups([{"group_id": "grp_1", "name": "Alicia", "group_type": "LivenessFace"}])
        assert node.get_parameter_value("group") == "Real person: Alicia"
        assert node.get_parameter_value("group_id") == "grp_1", "the id, not the label, is what must stay stable"

    def test_missing_group_keeps_selection_and_flags_a_badge_instead_of_resetting(
        self, granted: dict[str, int], no_group_fetch: dict[str, int]
    ) -> None:
        node = self._toggled_on(granted, no_group_fetch)
        node._apply_fetched_groups([{"group_id": "grp_1", "name": "Alice", "group_type": "LivenessFace"}])
        node.set_parameter_value("group", "Real person: Alice")
        assert node.get_parameter_value("group_id") == "grp_1"

        # The group was deleted; it's gone from the next refresh entirely.
        node._apply_fetched_groups([{"group_id": "grp_2", "name": "Bob", "group_type": "LivenessFace"}])

        assert node.get_parameter_value("group") == "Real person: Alice", (
            "falling back to the sentinel would register new media into a fresh virtual group "
            "instead of the real-person group the user actually chose"
        )
        assert node.get_parameter_value("group_id") == "grp_1"
        group_param = node.get_parameter_by_name("group")
        assert group_param is not None
        badge = group_param.get_badge()
        assert badge is not None
        assert "no longer exists" in badge.message

    def test_duplicate_names_get_disambiguated(self, granted: dict[str, int], no_group_fetch: dict[str, int]) -> None:
        node = self._toggled_on(granted, no_group_fetch)
        node._apply_fetched_groups(
            [
                {"group_id": "aaaaa1", "name": "Portrait", "group_type": "AIGC"},
                {"group_id": "bbbbb2", "name": "Portrait", "group_type": "AIGC"},
            ]
        )
        group_param = node.get_parameter_by_name("group")
        assert group_param is not None
        choices = group_param.find_elements_by_type(asset_module.Options)[0].choices
        labels = [c for c in choices if c.startswith("Virtual: Portrait")]
        assert len(labels) == 2
        assert len(set(labels)) == 2, "two groups sharing a name must not collide in the dropdown"
