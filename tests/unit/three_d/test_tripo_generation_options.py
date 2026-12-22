"""The generation options the three Tripo nodes share: delight, smart low poly, generate
parts, auto size, orientation and the two seeds.

Which versions take each option comes from Tripo's docs, except H3.5: the docs omit it,
and smart low poly was probed as unsupported there. Parts and auto size are left off
H3.5 until they are probed too.
"""

from __future__ import annotations

from typing import Any

import pytest
from griptape_nodes.exe_types.core_types import Parameter
from griptape_nodes.traits.options import Options

from griptape_nodes_library.three_d._tripo_utils import TripoEndpoint
from griptape_nodes_library.three_d.tripo_image_to_3d_generation import TripoImageTo3DGeneration
from griptape_nodes_library.three_d.tripo_multiview_to_3d_generation import TripoMultiviewTo3DGeneration
from griptape_nodes_library.three_d.tripo_text_to_3d_generation import TripoTextTo3DGeneration

P2 = "P2-20260801"
P1 = "P1-20260311"
H3_5 = "v3.5-20261108"
H3_1 = "v3.1-20260211"
H3_0 = "v3.0-20250812"
V1_4 = "v1.4-20240625"

FAKE_DATA_URI = "data:image/png;base64,iVBORw0KGgo="
ENDPOINTS = list(TripoEndpoint)
SWITCHES = ("delight", "smart_low_poly", "generate_parts", "auto_size")
OPTIONS = (*SWITCHES, "orientation", "model_seed", "texture_seed")


async def _stub_media_data_uri(*_args: Any, **_kwargs: Any) -> str:
    return FAKE_DATA_URI


@pytest.fixture(autouse=True)
def _stub_image(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in ("tripo_image_to_3d_generation", "tripo_multiview_to_3d_generation"):
        monkeypatch.setattr(f"griptape_nodes_library.three_d.{module}.prepare_media_data_uri", _stub_media_data_uri)


def _node(endpoint: TripoEndpoint, model_version: str = H3_1, /, **values: Any) -> Any:
    match endpoint:
        case TripoEndpoint.TEXT:
            node = TripoTextTo3DGeneration(name="Tripo")
            node.set_parameter_value("prompt", "a wooden chair")
        case TripoEndpoint.IMAGE:
            node = TripoImageTo3DGeneration(name="Tripo")
            node.set_parameter_value("image", FAKE_DATA_URI)
        case TripoEndpoint.MULTIVIEW:
            node = TripoMultiviewTo3DGeneration(name="Tripo")
            node.set_parameter_value("front_image", FAKE_DATA_URI)
            node.set_parameter_value("left_image", FAKE_DATA_URI)
        case _:
            msg = f"Unknown endpoint: {endpoint!r}"
            raise ValueError(msg)
    node.set_parameter_value("model_version", model_version)
    for name, value in values.items():
        node.set_parameter_value(name, value)
    return node


def _hidden(node: Any, name: str) -> bool:
    return next(parameter for parameter in node.parameters if parameter.name == name).hide is True


def _has(node: Any, name: str) -> bool:
    return any(parameter.name == name for parameter in node.parameters)


# (version, switches shown, orientation shown, seeds shown)
VERSION_OPTIONS = [
    (P2, {"delight", "auto_size"}, True, True),
    (P1, {"delight", "auto_size"}, True, True),
    (H3_5, {"delight"}, True, True),
    (H3_1, set(SWITCHES), True, True),
    (H3_0, set(SWITCHES), True, True),
    (V1_4, set(), False, False),
]


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize(("model_version", "switches", "orientation", "seeds"), VERSION_OPTIONS)
def test_each_version_offers_only_the_options_it_supports(
    endpoint: TripoEndpoint, model_version: str, switches: set[str], orientation: bool, seeds: bool
) -> None:
    if endpoint == TripoEndpoint.MULTIVIEW and model_version == V1_4:
        pytest.skip("Tripo has deprecated v1.4 on multiview, so the node migrates it to the default.")
    node = _node(endpoint, model_version)

    for name in SWITCHES:
        assert (not _hidden(node, name)) is (name in switches), name
    for name in ("model_seed", "texture_seed"):
        assert (not _hidden(node, name)) is seeds, name
    # Text has no source image, so it has no orientation to align.
    if endpoint == TripoEndpoint.TEXT:
        assert not _has(node, "orientation")
    else:
        assert (not _hidden(node, "orientation")) is orientation


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_options_are_omitted_until_changed(endpoint: TripoEndpoint) -> None:
    payload = await _node(endpoint)._build_payload()

    assert not any(name in payload for name in OPTIONS)


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_switches_are_sent_when_on(endpoint: TripoEndpoint) -> None:
    payload = await _node(endpoint, delight=True, smart_low_poly=True, auto_size=True)._build_payload()

    assert payload["delight"] is True
    assert payload["smart_low_poly"] is True
    assert payload["auto_size"] is True
    assert "generate_parts" not in payload


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_generate_parts_is_sent_with_texture_and_pbr_off(endpoint: TripoEndpoint) -> None:
    payload = await _node(endpoint, generate_parts=True, texture=False, pbr=False)._build_payload()

    assert payload["generate_parts"] is True
    assert payload["texture"] is False
    assert payload["pbr"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_generate_parts_with_texture_on_fails_before_the_request(endpoint: TripoEndpoint) -> None:
    with pytest.raises(ValueError, match="Texture turned off"):
        await _node(endpoint, generate_parts=True)._build_payload()


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_generate_parts_only_needs_texture_off_because_pbr_goes_out_off_with_it(endpoint: TripoEndpoint) -> None:
    """pbr is hidden while texture is off, so a stale pbr must not block parts."""
    payload = await _node(endpoint, generate_parts=True, texture=False, pbr=True)._build_payload()

    assert payload["generate_parts"] is True
    assert payload["pbr"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_generate_parts_with_smart_low_poly_fails_before_the_request(endpoint: TripoEndpoint) -> None:
    node = _node(endpoint, generate_parts=True, smart_low_poly=True, texture=False, pbr=False)

    with pytest.raises(ValueError, match="can't be combined"):
        await node._build_payload()


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", [TripoEndpoint.IMAGE, TripoEndpoint.MULTIVIEW])
async def test_orientation_is_sent_only_when_not_the_default(endpoint: TripoEndpoint) -> None:
    assert "orientation" not in await _node(endpoint, orientation="default")._build_payload()
    assert (await _node(endpoint, orientation="align_image")._build_payload())["orientation"] == "align_image"


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_seeds_are_sent_when_set_including_zero(endpoint: TripoEndpoint) -> None:
    payload = await _node(endpoint, model_seed=0, texture_seed=1234)._build_payload()

    assert payload["model_seed"] == 0
    assert payload["texture_seed"] == 1234


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_the_seeds_default_to_random(endpoint: TripoEndpoint) -> None:
    node = _node(endpoint)

    assert node.get_parameter_value("model_seed") == -1
    assert node.get_parameter_value("texture_seed") == -1


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_minus_one_is_random_even_after_a_seed_was_set(endpoint: TripoEndpoint) -> None:
    """ParameterInt turns a cleared field into 0, so random has to be a value the field keeps."""
    node = _node(endpoint, model_seed=42, texture_seed=7)
    node.set_parameter_value("model_seed", -1)
    node.set_parameter_value("texture_seed", -1)

    payload = await node._build_payload()

    assert "model_seed" not in payload
    assert "texture_seed" not in payload


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_one_seed_can_be_set_without_the_other(endpoint: TripoEndpoint) -> None:
    payload = await _node(endpoint, texture_seed=7)._build_payload()

    assert payload["texture_seed"] == 7
    assert "model_seed" not in payload


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_a_stale_option_is_not_sent_after_switching_to_a_version_without_it(endpoint: TripoEndpoint) -> None:
    node = _node(endpoint, H3_1, smart_low_poly=True, delight=True)
    node.set_parameter_value("model_version", H3_5)

    payload = await node._build_payload()

    assert payload["delight"] is True
    assert "smart_low_poly" not in payload


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_stale_generate_parts_is_not_sent_after_switching_to_a_version_without_it(
    endpoint: TripoEndpoint,
) -> None:
    node = _node(endpoint, H3_1, generate_parts=True, texture=False)
    node.set_parameter_value("model_version", H3_5)

    assert "generate_parts" not in await node._build_payload()


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", [TripoEndpoint.TEXT, TripoEndpoint.IMAGE])
async def test_v1_4_sends_none_of_the_options(endpoint: TripoEndpoint) -> None:
    node = _node(endpoint, H3_1, delight=True, auto_size=True, model_seed=5, texture_seed=6)
    node.set_parameter_value("model_version", V1_4)

    payload = await node._build_payload()

    assert not any(name in payload for name in OPTIONS)


# ----- the texture switch -----------------------------------------------------------

TEXTURE_GROUP = ("texture", "pbr", "texture_quality", "texture_alignment", "delight", "orientation", "texture_seed")


def _texture_group(node: Any) -> list[str]:
    return [name for name in TEXTURE_GROUP if _has(node, name)]


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_turning_texture_off_hides_every_texture_option_and_on_shows_them_again(endpoint: TripoEndpoint) -> None:
    node = _node(endpoint, H3_1)
    dependents = [name for name in _texture_group(node) if name != "texture"]

    assert not any(_hidden(node, name) for name in dependents)

    node.set_parameter_value("texture", False)
    assert all(_hidden(node, name) for name in dependents)
    assert not _hidden(node, "texture")
    # The shape options do not depend on texture.
    assert not any(_hidden(node, name) for name in ("smart_low_poly", "generate_parts", "auto_size", "model_seed"))

    node.set_parameter_value("texture", True)
    assert not any(_hidden(node, name) for name in dependents)


GEOMETRY_GROUP = (
    "geometry_quality",
    "quad",
    "face_limit",
    "smart_low_poly",
    "generate_parts",
    "auto_size",
    "model_seed",
)


def _members(node: Any, group_name: str) -> list[str]:
    group = node.get_group_by_name_or_element_id(group_name)
    return [parameter.name for parameter in group.find_elements_by_type(Parameter)]


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_the_options_are_grouped_into_texture_and_geometry(endpoint: TripoEndpoint) -> None:
    node = _node(endpoint)

    assert _members(node, "Texture") == _texture_group(node)
    assert _members(node, "Geometry") == [name for name in GEOMETRY_GROUP if _has(node, name)]


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_the_groups_start_expanded_so_the_editor_can_hide_them_when_empty(endpoint: TripoEndpoint) -> None:
    node = _node(endpoint)

    for name in ("Texture", "Geometry"):
        assert node.get_group_by_name_or_element_id(name).collapsed is False


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_texture_on_sends_the_texture_fields(endpoint: TripoEndpoint) -> None:
    payload = await _node(endpoint)._build_payload()

    assert payload["texture"] is True
    assert payload["pbr"] is True
    assert payload["texture_quality"] == "standard"


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_texture_off_sends_pbr_off_and_leaves_out_the_texture_only_fields(endpoint: TripoEndpoint) -> None:
    node = _node(
        endpoint, texture=False, pbr=True, texture_quality="detailed", delight=True, texture_seed=3, model_seed=4
    )
    if _has(node, "orientation"):
        node.set_parameter_value("orientation", "align_image")

    payload = await node._build_payload()

    assert payload["texture"] is False
    assert payload["pbr"] is False
    for name in ("texture_quality", "texture_alignment", "delight", "orientation", "texture_seed"):
        assert name not in payload, name
    assert payload["model_seed"] == 4


def _quality_choices(node: Any) -> list[str]:
    parameter = node.get_parameter_by_name("texture_quality")
    return parameter.find_elements_by_type(Options)[0].choices


# Probed live on text_to_model: every textured version but H3.5 took texture_quality=extreme.
@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize(
    ("model_version", "extreme"), [(P2, True), (P1, True), (H3_5, False), (H3_1, True), (H3_0, True)]
)
def test_extreme_texture_is_offered_only_where_the_version_accepts_it(
    endpoint: TripoEndpoint, model_version: str, *, extreme: bool
) -> None:
    node = _node(endpoint, model_version)

    assert ("extreme" in _quality_choices(node)) is extreme
    assert {"standard", "detailed"} <= set(_quality_choices(node))


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_extreme_texture_is_sent_when_chosen(endpoint: TripoEndpoint) -> None:
    payload = await _node(endpoint, H3_1, texture_quality="extreme")._build_payload()

    assert payload["texture_quality"] == "extreme"


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_switching_to_a_version_without_extreme_texture_resets_it(endpoint: TripoEndpoint) -> None:
    node = _node(endpoint, H3_1, texture_quality="extreme")

    node.set_parameter_value("model_version", H3_5)
    payload = await node._build_payload()

    assert node.get_parameter_value("texture_quality") == "standard"
    assert payload["texture_quality"] == "standard"

    node.set_parameter_value("model_version", H3_1)
    assert "extreme" in _quality_choices(node)
