from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import pytest
from griptape_nodes.exe_types.core_types import NodeError
from PIL import Image

import griptape_nodes_library.assets.modelark_library_client as modelark_client
import griptape_nodes_library.video.seedance_human_reference_asset as asset_module
from griptape_nodes_library.assets import get_provider_asset_byok, get_provider_asset_group, get_registered_asset_id
from griptape_nodes_library.proxy.provider_asset_access import ProviderAssetAccess, ProviderAssetAccessOutcome
from griptape_nodes_library.video import seedance_common
from griptape_nodes_library.video.seedance_human_reference_asset import SeedanceHumanReferenceAsset


def _image_data_uri(width: int, height: int) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color="red").save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"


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


@pytest.fixture
def denied(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Stub the access probe to DENIED and count how many times it is called."""
    calls = {"n": 0}

    def _probe() -> ProviderAssetAccess:
        calls["n"] += 1
        return ProviderAssetAccess(outcome=ProviderAssetAccessOutcome.DENIED, detail="request access from Foundry")

    monkeypatch.setattr(asset_module, "check_provider_asset_access", _probe)
    return calls


class TestByokAccessProbe:
    """Under BYOK the provider-asset access probe never runs, blocks, or badges."""

    def test_validate_before_run_neither_probes_nor_blocks_under_byok(
        self, denied: dict[str, int], no_group_fetch: dict[str, int]
    ) -> None:
        node = SeedanceHumanReferenceAsset(name="HRA")
        node.set_parameter_value("api_key_provider", value=True)

        assert node.validate_before_node_run() is None
        assert denied["n"] == 0

    def test_toggling_byok_on_clears_a_denied_badge(
        self, denied: dict[str, int], no_group_fetch: dict[str, int]
    ) -> None:
        node = SeedanceHumanReferenceAsset(name="HRA")
        node.set_parameter_value("asset_kind", "Image")
        kind_param = node.get_parameter_by_name("asset_kind")
        assert kind_param is not None
        assert kind_param.get_badge() is not None

        node.set_parameter_value("api_key_provider", value=True)

        assert kind_param.get_badge() is None
        assert denied["n"] == 1

    def test_toggling_byok_off_restores_the_denial(
        self, denied: dict[str, int], no_group_fetch: dict[str, int]
    ) -> None:
        node = SeedanceHumanReferenceAsset(name="HRA")
        node.set_parameter_value("api_key_provider", value=True)
        node.set_parameter_value("api_key_provider", value=False)

        exceptions = node.validate_before_node_run()
        assert exceptions
        assert "request access from Foundry" in str(exceptions[0])


class TestByokToggleOff:
    """With the toggle off, the node's params and behaviour must be unchanged from before BYOK."""

    def test_byok_params_are_hidden_by_default(self, granted: dict[str, int]) -> None:
        node = SeedanceHumanReferenceAsset(name="HRA")
        for param_name in ("group", "project_name", "name", "moderation", "verify_real_person"):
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


class TestProjectName:
    """project_name scopes the group picker and rides along in the built reference."""

    def test_default_is_the_default_project(self, granted: dict[str, int]) -> None:
        node = SeedanceHumanReferenceAsset(name="HRA")
        assert node.get_parameter_value("project_name") == "default"

    def test_refresh_groups_uses_the_selected_project(
        self, granted: dict[str, int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def _fetch_modelark_groups(*, project_name: str, **_kwargs: Any) -> tuple[list[Any], None]:
            captured["project_name"] = project_name
            return [], None

        monkeypatch.setattr(asset_module, "fetch_modelark_groups", _fetch_modelark_groups)

        node = SeedanceHumanReferenceAsset(name="HRA")
        node.set_parameter_value("api_key_provider", value=True)
        assert captured["project_name"] == "default"

        node.set_parameter_value("project_name", "studio-b")
        assert captured["project_name"] == "studio-b"

    def test_built_byok_reference_carries_the_selected_project(self, granted: dict[str, int]) -> None:
        node = SeedanceHumanReferenceAsset(name="HRA")
        node.set_parameter_value("api_key_provider", value=True)
        node.set_parameter_value("project_name", "studio-b")
        node.set_parameter_value("image", "https://example.com/a.png")

        ref = node._build_asset_reference()
        assert ref is not None
        assert ref.meta["project_name"] == "studio-b"


class TestByokGroupFetchTiming:
    """Groups are fetched only on a real toggle-on and the Refresh button -- never on load."""

    def test_construction_never_fetches(self, granted: dict[str, int], no_group_fetch: dict[str, int]) -> None:
        SeedanceHumanReferenceAsset(name="HRA")
        assert no_group_fetch["n"] == 0

    def test_toggle_on_fetches_once(self, granted: dict[str, int], no_group_fetch: dict[str, int]) -> None:
        node = SeedanceHumanReferenceAsset(name="HRA")

        node.set_parameter_value("api_key_provider", value=True)
        assert no_group_fetch["n"] == 1

        for param_name in ("group", "project_name", "name", "moderation", "verify_real_person"):
            param = node.get_parameter_by_name(param_name)
            assert param is not None
            assert not param.ui_options.get("hide")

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
        """A saved node whose toggle was already on must not fetch when the engine replays it.

        The engine restores a saved parameter value with `initial_setup=True`, which never calls
        `after_value_set` (see after_value_set's own comment on the toggle branch) -- so this is
        the actual replay mechanism, not a stand-in for it.
        """

        def _fail_if_called(*_args: Any, **_kwargs: Any) -> None:
            pytest.fail("loading a saved workflow with the toggle on must not touch the network")

        monkeypatch.setattr(modelark_client, "resolve_auth_info", _fail_if_called)
        monkeypatch.setattr(modelark_client, "resolve_proxy_credential", _fail_if_called)
        monkeypatch.setattr(modelark_client.httpx, "get", _fail_if_called)

        node = SeedanceHumanReferenceAsset(name="HRA")

        node.set_parameter_value("api_key_provider", value=True, initial_setup=True)

        assert node.get_parameter_value("api_key_provider") is True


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

    def test_missing_group_sharing_a_label_keeps_both_selectable(
        self, granted: dict[str, int], no_group_fetch: dict[str, int]
    ) -> None:
        node = self._toggled_on(granted, no_group_fetch)
        node._apply_fetched_groups([{"group_id": "grp_1", "name": "Alice", "group_type": "LivenessFace"}])
        node.set_parameter_value("group", "Real person: Alice")

        # A different group with the same label is listed; the saved one is not.
        node._apply_fetched_groups([{"group_id": "grp_2", "name": "Alice", "group_type": "LivenessFace"}])

        assert node._group_lookup["Real person: Alice"] == ("grp_2", "LivenessFace")
        assert node._group_lookup["Real person: Alice (grp_1)"] == ("grp_1", "LivenessFace")
        assert node.get_parameter_value("group") == "Real person: Alice (grp_1)"
        assert node.get_parameter_value("group_id") == "grp_1"

        node.set_parameter_value("group", "Real person: Alice")

        assert node.get_parameter_value("group_id") == "grp_2"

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


class TestMediaLimits:
    """ModelArk media limits, checked only for BYOK and only when the bytes are readable."""

    def test_image_within_limits_is_fine(self) -> None:
        assert SeedanceHumanReferenceAsset._check_image_limits(_image_data_uri(1000, 1000)) is None

    def test_image_edge_too_small(self) -> None:
        violation = SeedanceHumanReferenceAsset._check_image_limits(_image_data_uri(200, 200))
        assert violation is not None
        assert "300-6000px" in violation

    def test_image_edge_too_large(self) -> None:
        violation = SeedanceHumanReferenceAsset._check_image_limits(_image_data_uri(6500, 1000))
        assert violation is not None
        assert "300-6000px" in violation

    def test_image_aspect_ratio_out_of_range(self) -> None:
        # 1000x3000 is within the edge range (300-6000) but its 0.33 aspect ratio is below 0.4.
        violation = SeedanceHumanReferenceAsset._check_image_limits(_image_data_uri(1000, 3000))
        assert violation is not None
        assert "aspect ratio" in violation

    def test_image_limits_skip_unreadable_remote_url(self) -> None:
        assert SeedanceHumanReferenceAsset._check_image_limits("https://example.com/a.png") is None

    def test_video_within_size_limit_is_fine(self, tmp_path: Path) -> None:
        video_path = tmp_path / "small.mp4"
        video_path.write_bytes(b"0" * 1024)
        assert (
            SeedanceHumanReferenceAsset._check_byte_size_limit(
                str(video_path), max_bytes=200 * 1024 * 1024, label="video"
            )
            is None
        )

    def test_video_over_size_limit(self, tmp_path: Path) -> None:
        video_path = tmp_path / "big.mp4"
        video_path.write_bytes(b"0" * (201 * 1024 * 1024))
        violation = SeedanceHumanReferenceAsset._check_byte_size_limit(
            str(video_path), max_bytes=200 * 1024 * 1024, label="video"
        )
        assert violation is not None
        assert "200 MB" in violation

    def test_audio_over_size_limit(self, tmp_path: Path) -> None:
        audio_path = tmp_path / "big.wav"
        audio_path.write_bytes(b"0" * (16 * 1024 * 1024))
        violation = SeedanceHumanReferenceAsset._check_audio_limits(str(audio_path))
        assert violation is not None
        assert "15 MB" in violation

    def test_audio_wrong_subtype(self, tmp_path: Path) -> None:
        audio_path = tmp_path / "small.ogg"
        audio_path.write_bytes(b"0" * 1024)
        violation = SeedanceHumanReferenceAsset._check_audio_limits(str(audio_path))
        assert violation is not None
        assert "wav or mp3" in violation

    @pytest.mark.parametrize("subtype", ["mpeg", "x-wav", "wave", "vnd.wave", "MPEG"])
    def test_audio_data_uri_alias_subtypes_are_accepted(self, subtype: str) -> None:
        data_uri = f"data:audio/{subtype};base64,{base64.b64encode(b'0' * 1024).decode()}"
        assert SeedanceHumanReferenceAsset._check_audio_limits(data_uri) is None

    def test_audio_data_uri_unaccepted_subtype_is_rejected(self) -> None:
        data_uri = f"data:audio/ogg;base64,{base64.b64encode(b'0' * 1024).decode()}"
        violation = SeedanceHumanReferenceAsset._check_audio_limits(data_uri)
        assert violation is not None
        assert "ogg" in violation

    def test_audio_wav_within_limits_is_fine(self, tmp_path: Path) -> None:
        audio_path = tmp_path / "small.wav"
        audio_path.write_bytes(b"0" * 1024)
        assert SeedanceHumanReferenceAsset._check_audio_limits(str(audio_path)) is None

    def test_validate_before_run_skips_media_limits_when_byok_is_off(self, granted: dict[str, int]) -> None:
        node = SeedanceHumanReferenceAsset(name="HRA")
        node.set_parameter_value("image", _image_data_uri(50, 50))
        assert node.validate_before_node_run() is None

    def test_validate_before_run_blocks_on_a_media_limit_violation_when_byok_is_on(
        self, granted: dict[str, int], no_group_fetch: dict[str, int]
    ) -> None:
        node = SeedanceHumanReferenceAsset(name="HRA")
        node.set_parameter_value("api_key_provider", value=True)
        node.set_parameter_value("image", _image_data_uri(50, 50))

        exceptions = node.validate_before_node_run()
        assert exceptions
        assert "300-6000px" in str(exceptions[-1])


class TestSavedWorkflowCompat:
    """A workflow saved before the customer-account toggle existed must load unchanged."""

    def test_old_saved_params_and_values_survive_with_new_params_defaulted(
        self, granted: dict[str, int], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only replays the params an old save would have had (asset_kind/video), the way the
        engine replays a saved workflow -- with initial_setup=True, so after_value_set never
        fires and the toggle's off->on fetch cannot be triggered by loading."""

        def _fail_if_called(*_args: Any, **_kwargs: Any) -> None:
            pytest.fail("loading an old saved workflow must not touch the network")

        monkeypatch.setattr(modelark_client, "resolve_auth_info", _fail_if_called)
        monkeypatch.setattr(modelark_client, "resolve_proxy_credential", _fail_if_called)
        monkeypatch.setattr(modelark_client.httpx, "get", _fail_if_called)

        node = SeedanceHumanReferenceAsset(name="HRA")
        node.set_parameter_value("asset_kind", "Video", initial_setup=True)
        node.set_parameter_value("video", "https://example.com/clip.mp4", initial_setup=True)

        # The old params kept their saved values.
        assert node.get_parameter_value("asset_kind") == "Video"
        assert node.get_parameter_value("video").value == "https://example.com/clip.mp4"

        # Params that didn't exist before this change take their defaults.
        assert node.get_parameter_value("api_key_provider") is False
        assert node.get_parameter_value("group") == "New virtual portrait group"
        assert node.get_parameter_value("group_id") == ""
        assert node.get_parameter_value("group_type") == "AIGC"
        assert node.get_parameter_value("name") == ""
        assert node.get_parameter_value("moderation") == "Default"

        # The node behaves exactly as it did before BYOK existed.
        ref = node._build_asset_reference()
        assert ref is not None
        assert get_provider_asset_byok(ref) is False


class _AssetResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload


class _AssetRoutes:
    """An `httpx.AsyncClient` stand-in for proxy/v2/assets, recording every request."""

    calls: list[tuple[str, str, dict[str, Any] | None]] = []  # noqa: RUF012
    poll_reply: dict[str, Any] = {}  # noqa: RUF012
    library_queries: list[dict[str, Any]] = []  # noqa: RUF012
    # When set, the library listing returns this (body, error) instead of listing the polled asset.
    library_reply: tuple[dict[str, Any] | None, str | None] | None = None
    secrets: dict[str, str] = {}  # noqa: RUF012

    async def __aenter__(self) -> _AssetRoutes:
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None

    async def post(self, url: str, *, json: dict[str, Any], **_: Any) -> _AssetResponse:
        type(self).calls.append(("POST", url, json))
        return _AssetResponse({"provider_asset_id": f"prov-{len(type(self).calls)}"})

    async def get(self, url: str, **_: Any) -> _AssetResponse:
        type(self).calls.append(("GET", url, None))
        return _AssetResponse(type(self).poll_reply)


@pytest.fixture
def asset_routes(monkeypatch: pytest.MonkeyPatch, no_group_fetch: dict[str, int]) -> type[_AssetRoutes]:
    """Mock the asset routes and every credential the registration resolves."""

    async def _headers(token: str, *, attribution: bool) -> dict[str, str]:  # noqa: ARG001
        return {"Authorization": f"Bearer {token}"}

    monkeypatch.setattr(_AssetRoutes, "calls", [])
    monkeypatch.setattr(_AssetRoutes, "poll_reply", {"status": "ACTIVE", "asset_id": "asset-1", "group_id": "grp-new"})
    monkeypatch.setattr(_AssetRoutes, "library_queries", [])
    monkeypatch.setattr(_AssetRoutes, "library_reply", None)
    monkeypatch.setattr(_AssetRoutes, "secrets", {"BYTEPLUS_ACCESS_KEY": "ak-account-1"})

    def _fetch_library(**query: Any) -> tuple[dict[str, Any] | None, str | None]:
        _AssetRoutes.library_queries.append(query)
        if _AssetRoutes.library_reply is not None:
            return _AssetRoutes.library_reply
        asset_id = _AssetRoutes.poll_reply.get("asset_id")
        item = {"asset_id": asset_id, "status": "Active", "preview_url": f"https://modelark.example/{asset_id}.png"}
        return {"items": [item], "total": 1, "page": 1, "page_size": 20}, None

    monkeypatch.setattr(asset_module, "fetch_modelark_library", _fetch_library)
    monkeypatch.setattr(asset_module, "get_secret", lambda name, *, error_on_missing: _AssetRoutes.secrets.get(name))
    monkeypatch.setattr(seedance_common.httpx, "AsyncClient", _AssetRoutes)
    monkeypatch.setattr(seedance_common, "build_griptape_cloud_headers_async", _headers)
    monkeypatch.setattr(seedance_common, "resolve_auth_info", lambda _config: "ak-sk")
    monkeypatch.setattr(seedance_common, "require_proxy_credential", lambda _name, *, attempted: "tok")
    return _AssetRoutes


def _byok_node() -> SeedanceHumanReferenceAsset:
    node = SeedanceHumanReferenceAsset(name="HRA")
    node.set_parameter_value("api_key_provider", value=True)
    node.set_parameter_value("image", "https://example.com/portrait.png")
    node.set_parameter_value("name", "Hero")
    return node


def _posts(routes: type[_AssetRoutes]) -> list[dict[str, Any] | None]:
    return [body for method, _url, body in routes.calls if method == "POST"]


class TestByokRegistersOnRun:
    """Under BYOK the node registers its media once and outputs the registered reference."""

    @pytest.mark.asyncio
    async def test_run_registers_and_outputs_the_registered_reference(self, asset_routes: type[_AssetRoutes]) -> None:
        node = _byok_node()
        node.set_parameter_value("project_name", "studio-b")

        await node.aprocess()

        assert _posts(asset_routes) == [
            {
                "url": "https://example.com/portrait.png",
                "provider": "byteplus_ark",
                "provider_body": {"asset_type": "Image", "moderation": {"Strategy": "Default"}},
                "group_type": "AIGC",
                "project_name": "studio-b",
                "name": "Hero",
            }
        ]
        ref = node.parameter_output_values["asset_reference"]
        assert get_registered_asset_id(ref) == "asset-1"
        assert ref.value == "asset://asset-1"
        assert get_provider_asset_byok(ref) is True
        assert node.get_parameter_value("registered_asset_id") == "asset-1"

    @pytest.mark.asyncio
    async def test_run_shows_the_asset_as_modelark_lists_it(self, asset_routes: type[_AssetRoutes]) -> None:
        node = _byok_node()

        await node.aprocess()

        assert asset_routes.library_queries[0]["group_id"] == "grp-new"
        assert node.parameter_output_values["asset_id"] == "asset-1"
        assert node.parameter_output_values["registration_status"] == (
            "Registered in your ModelArk account · Status: Active"
        )
        assert node.parameter_output_values["asset_preview"].value == "https://modelark.example/asset-1.png"

    @pytest.mark.asyncio
    async def test_rerun_shows_the_reused_asset(self, asset_routes: type[_AssetRoutes]) -> None:
        node = _byok_node()
        await node.aprocess()
        node.parameter_output_values.clear()

        await node.aprocess()

        assert asset_routes.library_queries[-1]["group_id"] == "grp-new"
        assert node.parameter_output_values["asset_id"] == "asset-1"
        assert node.parameter_output_values["registration_status"].startswith("Already registered")

    @pytest.mark.asyncio
    async def test_unchanged_rerun_reuses_the_asset_without_calling_the_api(
        self, asset_routes: type[_AssetRoutes]
    ) -> None:
        node = _byok_node()
        await node.aprocess()
        asset_routes.calls.clear()

        await node.aprocess()

        assert asset_routes.calls == []
        assert get_registered_asset_id(node.parameter_output_values["asset_reference"]) == "asset-1"

    @pytest.mark.asyncio
    async def test_reopened_workflow_reuses_the_saved_asset(self, asset_routes: type[_AssetRoutes]) -> None:
        node = _byok_node()
        await node.aprocess()
        saved = {
            name: node.get_parameter_value(name)
            for name in ("api_key_provider", "image", "name", "registered_asset_id", "registered_fingerprint")
        }
        asset_routes.calls.clear()

        reopened = SeedanceHumanReferenceAsset(name="HRA")
        for name, value in saved.items():
            reopened.set_parameter_value(name, value, initial_setup=True)
        await reopened.aprocess()

        assert asset_routes.calls == []
        assert get_registered_asset_id(reopened.parameter_output_values["asset_reference"]) == "asset-1"

    @pytest.mark.parametrize(
        ("param_name", "value"),
        [
            ("image", "https://example.com/other.png"),
            ("name", "Villain"),
            ("project_name", "studio-b"),
            ("moderation", "Skip"),
            ("group_id", "group-9"),
            ("group_type", "LivenessFace"),
        ],
    )
    @pytest.mark.asyncio
    async def test_changing_a_registration_input_registers_again(
        self, asset_routes: type[_AssetRoutes], param_name: str, value: str
    ) -> None:
        node = _byok_node()
        await node.aprocess()
        asset_routes.poll_reply = {"status": "ACTIVE", "asset_id": "asset-2"}

        node.set_parameter_value(param_name, value)
        assert get_registered_asset_id(node._build_asset_reference()) is None
        await node.aprocess()

        assert len(_posts(asset_routes)) == 2  # noqa: PLR2004
        assert get_registered_asset_id(node.parameter_output_values["asset_reference"]) == "asset-2"

    @pytest.mark.asyncio
    async def test_rerun_reuses_a_listed_asset_without_registering(self, asset_routes: type[_AssetRoutes]) -> None:
        node = _byok_node()
        await node.aprocess()
        node.parameter_output_values.clear()

        await node.aprocess()

        assert len(_posts(asset_routes)) == 1
        assert asset_routes.library_queries[-1]["group_id"] == "grp-new"
        assert get_registered_asset_id(node.parameter_output_values["asset_reference"]) == "asset-1"
        assert node.parameter_output_values["registration_status"] == (
            "Already registered in your ModelArk account · Status: Active"
        )
        assert node.parameter_output_values["asset_preview"].value == "https://modelark.example/asset-1.png"

    @pytest.mark.asyncio
    async def test_rerun_registers_again_when_the_asset_was_deleted(self, asset_routes: type[_AssetRoutes]) -> None:
        node = _byok_node()
        await node.aprocess()
        asset_routes.library_reply = ({"items": [], "total": 0, "page": 1, "page_size": 20}, None)
        asset_routes.poll_reply = {"status": "ACTIVE", "asset_id": "asset-2", "group_id": "grp-new"}

        await node.aprocess()

        assert len(_posts(asset_routes)) == 2  # noqa: PLR2004
        assert get_registered_asset_id(node.parameter_output_values["asset_reference"]) == "asset-2"
        assert node.get_parameter_value("registered_asset_id") == "asset-2"

    @pytest.mark.asyncio
    async def test_changing_the_byok_account_registers_again(self, asset_routes: type[_AssetRoutes]) -> None:
        node = _byok_node()
        await node.aprocess()
        asset_routes.poll_reply = {"status": "ACTIVE", "asset_id": "asset-2", "group_id": "grp-new"}

        asset_routes.secrets["BYTEPLUS_ACCESS_KEY"] = "ak-account-2"
        assert get_registered_asset_id(node._build_asset_reference()) is None
        await node.aprocess()

        assert len(_posts(asset_routes)) == 2  # noqa: PLR2004
        assert get_registered_asset_id(node.parameter_output_values["asset_reference"]) == "asset-2"

    def test_fingerprint_does_not_contain_the_access_key(self, asset_routes: type[_AssetRoutes]) -> None:
        node = _byok_node()

        assert "ak-account-1" not in node._fingerprint("Image", "https://example.com/portrait.png")

    @pytest.mark.asyncio
    async def test_rerun_reuses_the_asset_when_the_listing_errors(self, asset_routes: type[_AssetRoutes]) -> None:
        node = _byok_node()
        await node.aprocess()
        asset_routes.library_reply = (None, "Could not list ModelArk assets: HTTP 503 Service Unavailable")

        await node.aprocess()

        assert len(_posts(asset_routes)) == 1
        assert get_registered_asset_id(node.parameter_output_values["asset_reference"]) == "asset-1"
        assert node.parameter_output_values["asset_id"] == "asset-1"
        assert node.parameter_output_values["registration_status"] == (
            "Already registered in your ModelArk account; its listing is unavailable: "
            "Could not list ModelArk assets: HTTP 503 Service Unavailable"
        )

    @pytest.mark.asyncio
    async def test_fresh_registration_reports_an_unavailable_listing(self, asset_routes: type[_AssetRoutes]) -> None:
        asset_routes.library_reply = (None, "Could not list ModelArk assets: HTTP 503 Service Unavailable")
        node = _byok_node()

        await node.aprocess()

        assert get_registered_asset_id(node.parameter_output_values["asset_reference"]) == "asset-1"
        assert node.parameter_output_values["registration_status"] == (
            "Registered in your ModelArk account; its listing is unavailable: "
            "Could not list ModelArk assets: HTTP 503 Service Unavailable"
        )

    @pytest.mark.asyncio
    async def test_failed_registration_surfaces_modelark_details(self, asset_routes: type[_AssetRoutes]) -> None:
        asset_routes.poll_reply = {"status": "FAILED", "status_detail": {"details": "Face not detected."}}
        node = _byok_node()

        with pytest.raises(NodeError, match="Face not detected"):
            await node.aprocess()

        assert node.get_parameter_value("registered_asset_id") == ""
        assert node.parameter_output_values["registration_status"].startswith("Registration failed:")
        assert "Face not detected" in node.parameter_output_values["registration_status"]


class TestGriptapeAccountRun:
    @pytest.mark.asyncio
    async def test_run_outputs_the_unregistered_reference_without_calling_the_api(
        self, asset_routes: type[_AssetRoutes], granted: dict[str, int]
    ) -> None:
        node = SeedanceHumanReferenceAsset(name="HRA")
        node.set_parameter_value("image", "https://example.com/portrait.png")

        await node.aprocess()

        assert asset_routes.calls == []
        ref = node.parameter_output_values["asset_reference"]
        assert get_provider_asset_byok(ref) is False
        assert get_registered_asset_id(ref) is None
        assert ref.value == "https://example.com/portrait.png"


class TestUnresolvedGroupPick:
    """A group pick the stale lookup can't resolve must block the run, not register as virtual."""

    def _pick_unresolvable_group(self) -> SeedanceHumanReferenceAsset:
        node = SeedanceHumanReferenceAsset(name="HRA")
        node.set_parameter_value("api_key_provider", value=True)
        node.set_parameter_value("image", "https://example.com/portrait.png")
        # A reopened workflow: the dropdown still lists the saved label, the lookup does not.
        node._update_option_choices(
            "group", ["New virtual portrait group", "Real person: Alice"], "New virtual portrait group"
        )
        node.set_parameter_value("group", "Real person: Alice")
        return node

    def test_unresolvable_pick_blocks_the_run(self, granted: dict[str, int], no_group_fetch: dict[str, int]) -> None:
        node = self._pick_unresolvable_group()

        exceptions = node.validate_before_node_run()

        assert exceptions
        assert "Refresh the group list, then pick the group again" in str(exceptions[0])

    def test_re_picking_the_same_label_stays_unresolved(
        self, granted: dict[str, int], no_group_fetch: dict[str, int]
    ) -> None:
        node = self._pick_unresolvable_group()

        node.set_parameter_value("group", "Real person: Alice")

        assert node.validate_before_node_run()

    def test_sentinel_pick_does_not_block(self, granted: dict[str, int], no_group_fetch: dict[str, int]) -> None:
        node = self._pick_unresolvable_group()

        node.set_parameter_value("group", "New virtual portrait group")

        assert node.validate_before_node_run() is None
