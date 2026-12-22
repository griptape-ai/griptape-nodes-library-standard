from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from griptape.artifacts import ImageUrlArtifact
from griptape_nodes.exe_types.core_types import Parameter, ParameterGroup
from griptape_nodes.exe_types.param_types.parameter_bool import ParameterBool
from griptape_nodes.exe_types.param_types.parameter_int import ParameterInt
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.files.project_file import ProjectFileDestination
from griptape_nodes.traits.options import Options

from griptape_nodes_library.proxy import ArtifactKind
from griptape_nodes_library.three_d.three_d_artifact import ThreeDUrlArtifact

if TYPE_CHECKING:
    from collections.abc import Callable

    from griptape_nodes_library.proxy import GriptapeProxyNode

logger = logging.getLogger("griptape_nodes")


class TripoEndpoint(StrEnum):
    """The Tripo task types this library exposes as nodes."""

    TEXT = "text_to_model"
    IMAGE = "image_to_model"
    MULTIVIEW = "multiview_to_model"


class TripoCapability(StrEnum):
    """An optional request field whose support varies by model version and by endpoint.

    ``TEXTURE`` covers the ``texture`` / ``pbr`` / ``texture_quality`` trio, which
    Tripo documents and accepts as a set rather than individually. ``SEED`` covers
    ``model_seed`` and ``texture_seed`` the same way. ``EXTREME_TEXTURE`` is the 8K
    ``texture_quality`` value, which H3.5 rejects although it takes the other two.
    """

    TEXTURE = "texture"
    GEOMETRY_QUALITY = "geometry_quality"
    TEXTURE_ALIGNMENT = "texture_alignment"
    NEGATIVE_PROMPT = "negative_prompt"
    QUAD = "quad"
    FACE_LIMIT = "face_limit"
    DELIGHT = "delight"
    SMART_LOW_POLY = "smart_low_poly"
    GENERATE_PARTS = "generate_parts"
    AUTO_SIZE = "auto_size"
    ORIENTATION = "orientation"
    SEED = "seed"
    EXTREME_TEXTURE = "extreme_texture"


@dataclass(frozen=True)
class TripoModelVersion:
    """One Tripo model version: the wire value, how to describe it, and where it works.

    ``capabilities`` is what the model itself supports. The fields a node actually
    sends are that set intersected with the endpoint's own capabilities, because a
    capability needs both a model that implements it and an endpoint that has a
    parameter for it -- ``NEGATIVE_PROMPT`` is meaningless without a prompt, and
    ``TEXTURE_ALIGNMENT`` without a source image.
    """

    value: str
    label: str
    subtitle: str
    endpoints: frozenset[TripoEndpoint]
    capabilities: frozenset[TripoCapability]


_EVERY_ENDPOINT = frozenset(TripoEndpoint)

# Optional fields each endpoint exposes as a node parameter at all.
_ENDPOINT_CAPABILITIES: dict[TripoEndpoint, frozenset[TripoCapability]] = {
    TripoEndpoint.TEXT: frozenset(
        {
            TripoCapability.TEXTURE,
            TripoCapability.GEOMETRY_QUALITY,
            TripoCapability.NEGATIVE_PROMPT,
            TripoCapability.QUAD,
            TripoCapability.FACE_LIMIT,
            TripoCapability.DELIGHT,
            TripoCapability.SMART_LOW_POLY,
            TripoCapability.GENERATE_PARTS,
            TripoCapability.AUTO_SIZE,
            TripoCapability.SEED,
            TripoCapability.EXTREME_TEXTURE,
        }
    ),
    TripoEndpoint.IMAGE: frozenset(
        {
            TripoCapability.TEXTURE,
            TripoCapability.GEOMETRY_QUALITY,
            TripoCapability.TEXTURE_ALIGNMENT,
            TripoCapability.QUAD,
            TripoCapability.FACE_LIMIT,
            TripoCapability.DELIGHT,
            TripoCapability.SMART_LOW_POLY,
            TripoCapability.GENERATE_PARTS,
            TripoCapability.AUTO_SIZE,
            TripoCapability.ORIENTATION,
            TripoCapability.SEED,
            TripoCapability.EXTREME_TEXTURE,
        }
    ),
    TripoEndpoint.MULTIVIEW: frozenset(
        {
            TripoCapability.TEXTURE,
            TripoCapability.GEOMETRY_QUALITY,
            TripoCapability.TEXTURE_ALIGNMENT,
            TripoCapability.QUAD,
            TripoCapability.FACE_LIMIT,
            TripoCapability.DELIGHT,
            TripoCapability.SMART_LOW_POLY,
            TripoCapability.GENERATE_PARTS,
            TripoCapability.AUTO_SIZE,
            TripoCapability.ORIENTATION,
            TripoCapability.SEED,
            TripoCapability.EXTREME_TEXTURE,
        }
    ),
}

_DOCS_URLS: dict[TripoEndpoint, str] = {
    TripoEndpoint.TEXT: "https://developers.tripo3d.ai/en/docs/generation-text-to-model/p",
    TripoEndpoint.IMAGE: "https://developers.tripo3d.ai/en/docs/generation-image-to-model/p",
    TripoEndpoint.MULTIVIEW: "https://developers.tripo3d.ai/en/docs/generation-multiview-to-model/p",
}

P2_MODEL_VERSION = "P2-20260801"
H3_5_MODEL_VERSION = "v3.5-20261108"

# P2 face_limit ranges (Tripo v3 docs, P Series). Checked client-side so a bad value
# fails with a clear message rather than an opaque 400 from the provider.
P2_FACE_LIMIT_MIN = 48
P2_FACE_LIMIT_MAX_TRIANGLE = 50000
P2_FACE_LIMIT_MAX_QUAD = 25000

# The versions Tripo currently generates on: the P series, then the H3 line, each newest
# first. `label` stays short because it is what the collapsed dropdown shows; the build
# date and the tradeoff go in `subtitle`, which the UI renders as a secondary line on the
# open row. P1 and the
# H3 (v3.x) line are separate model families rather than successive versions, so the
# labels name the family instead of leaving the dates to imply an ordering.
MODEL_VERSIONS: tuple[TripoModelVersion, ...] = (
    TripoModelVersion(
        value=P2_MODEL_VERSION,
        label="P2",
        subtitle="Preview; low-poly with quad mesh output (2026-08-01)",
        endpoints=_EVERY_ENDPOINT,
        capabilities=frozenset(
            {
                TripoCapability.TEXTURE,
                TripoCapability.TEXTURE_ALIGNMENT,
                TripoCapability.NEGATIVE_PROMPT,
                TripoCapability.QUAD,
                TripoCapability.FACE_LIMIT,
                TripoCapability.DELIGHT,
                TripoCapability.ORIENTATION,
                TripoCapability.AUTO_SIZE,
                TripoCapability.SEED,
                TripoCapability.EXTREME_TEXTURE,
            }
        ),
    ),
    TripoModelVersion(
        value="P1-20260311",
        label="P1",
        subtitle="Premium; low-poly, stable topology (2026-03-11)",
        endpoints=_EVERY_ENDPOINT,
        capabilities=frozenset(
            {
                TripoCapability.TEXTURE,
                TripoCapability.TEXTURE_ALIGNMENT,
                TripoCapability.NEGATIVE_PROMPT,
                TripoCapability.FACE_LIMIT,
                TripoCapability.DELIGHT,
                TripoCapability.ORIENTATION,
                TripoCapability.AUTO_SIZE,
                TripoCapability.SEED,
                TripoCapability.EXTREME_TEXTURE,
            }
        ),
    ),
    TripoModelVersion(
        value=H3_5_MODEL_VERSION,
        label="H3.5",
        subtitle="Preview, limited access; highest detail, geometry control (2026-11-08)",
        endpoints=_EVERY_ENDPOINT,
        # Tripo rejects quad=true on H3.5 (code 1004, "quad is not supported by model
        # v3.5-20261108"), and lists smart low-poly as unsupported too. Parts and auto
        # size are undocumented for it, so they stay off until probed.
        capabilities=frozenset(
            {
                TripoCapability.TEXTURE,
                TripoCapability.GEOMETRY_QUALITY,
                TripoCapability.TEXTURE_ALIGNMENT,
                TripoCapability.NEGATIVE_PROMPT,
                TripoCapability.DELIGHT,
                TripoCapability.ORIENTATION,
                TripoCapability.SEED,
            }
        ),
    ),
    TripoModelVersion(
        value="v3.1-20260211",
        label="H3 v3.1",
        subtitle="High detail, geometry control (2026-02-11)",
        endpoints=_EVERY_ENDPOINT,
        capabilities=frozenset(
            {
                TripoCapability.TEXTURE,
                TripoCapability.GEOMETRY_QUALITY,
                TripoCapability.TEXTURE_ALIGNMENT,
                TripoCapability.NEGATIVE_PROMPT,
                TripoCapability.DELIGHT,
                TripoCapability.SMART_LOW_POLY,
                TripoCapability.GENERATE_PARTS,
                TripoCapability.AUTO_SIZE,
                TripoCapability.ORIENTATION,
                TripoCapability.SEED,
                TripoCapability.EXTREME_TEXTURE,
            }
        ),
    ),
    TripoModelVersion(
        value="v3.0-20250812",
        label="H3 v3.0",
        subtitle="High detail, geometry control (2025-08-12)",
        endpoints=_EVERY_ENDPOINT,
        capabilities=frozenset(
            {
                TripoCapability.TEXTURE,
                TripoCapability.GEOMETRY_QUALITY,
                TripoCapability.TEXTURE_ALIGNMENT,
                TripoCapability.NEGATIVE_PROMPT,
                TripoCapability.DELIGHT,
                TripoCapability.SMART_LOW_POLY,
                TripoCapability.GENERATE_PARTS,
                TripoCapability.AUTO_SIZE,
                TripoCapability.ORIENTATION,
                TripoCapability.SEED,
                TripoCapability.EXTREME_TEXTURE,
            }
        ),
    ),
    TripoModelVersion(
        value="v1.4-20240625",
        label="v1.4",
        subtitle="Legacy; basic parameters only (2024-06-25)",
        # Rejected on multiview_to_model with Tripo code 2015 ("the version has been
        # deprecated"), though still generating on the text and image endpoints.
        endpoints=frozenset({TripoEndpoint.TEXT, TripoEndpoint.IMAGE}),
        capabilities=frozenset(),
    ),
)

# One default for every endpoint, so two Tripo nodes in the same workflow don't start on
# models from different families. `_raise_if_misconfigured` enforces that each endpoint
# actually offers it.
DEFAULT_MODEL_VERSION = "v3.1-20260211"

# Versions Tripo has deprecated, mapped to the current version a stored value becomes.
# Same shape and contract as ``ModelAccessComponent``'s ``deprecated_values``: a key is
# accepted wherever a value is assigned, migrated to its canonical choice, and never
# offered as a fresh selection.
#
# Tripo answers a deprecated version with code 2015 and no generation, so leaving one
# selectable only offers a guaranteed failure. Keyed per endpoint because deprecation
# is per endpoint: v1.4 still generates on text and image.
DEPRECATED_VERSIONS: dict[TripoEndpoint, dict[str, str]] = {
    TripoEndpoint.TEXT: {
        "Turbo-v1.0-20250506": DEFAULT_MODEL_VERSION,
        "v2.0-20240919": DEFAULT_MODEL_VERSION,
        "v2.5-20250123": DEFAULT_MODEL_VERSION,
    },
    TripoEndpoint.IMAGE: {
        "Turbo-v1.0-20250506": DEFAULT_MODEL_VERSION,
        "v2.0-20240919": DEFAULT_MODEL_VERSION,
        "v2.5-20250123": DEFAULT_MODEL_VERSION,
    },
    TripoEndpoint.MULTIVIEW: {
        "v2.0-20240919": DEFAULT_MODEL_VERSION,
        "v2.5-20250123": DEFAULT_MODEL_VERSION,
        "v1.4-20240625": DEFAULT_MODEL_VERSION,
    },
}


def versions_for(endpoint: TripoEndpoint) -> tuple[TripoModelVersion, ...]:
    """The live versions this endpoint generates on, in display order."""
    return tuple(version for version in MODEL_VERSIONS if endpoint in version.endpoints)


def version_choices(endpoint: TripoEndpoint) -> list[str]:
    """Values the ``model_version`` parameter accepts, current plus deprecated.

    ``Options`` rewrites an assigned value that is outside ``choices`` to
    ``choices[0]``, so a deprecated value has to be here for a saved workflow's stored
    value to survive long enough for ``migrate_version`` to translate it. Deprecated
    values are deliberately absent from ``dropdown_row_data``, which is what the UI
    offers.
    """
    return [version.value for version in versions_for(endpoint)] + list(DEPRECATED_VERSIONS[endpoint])


def dropdown_row_data(endpoint: TripoEndpoint) -> list[dict[str, str]]:
    """Rich dropdown rows for the live versions: the P series, then the H3 line, each newest first."""
    return [
        {"name": version.value, "label": version.label, "subtitle": version.subtitle}
        for version in versions_for(endpoint)
    ]


def supports(endpoint: TripoEndpoint, model_version: str, capability: TripoCapability) -> bool:
    """Whether this endpoint sends ``capability`` for ``model_version``.

    An unknown version supports nothing, so a version Tripo adds is inert until it
    is declared in ``MODEL_VERSIONS`` rather than silently inheriting fields the
    model may reject.
    """
    if capability not in _ENDPOINT_CAPABILITIES[endpoint]:
        return False
    for version in versions_for(endpoint):
        if version.value == model_version:
            return capability in version.capabilities
    return False


def migrate_version(endpoint: TripoEndpoint, value: Any) -> str | None:
    """The canonical version ``value`` migrates to if it is a deprecated key, else None.

    Non-``str`` input returns None: a connected upstream value isn't a dropdown token
    this table covers.
    """
    if not isinstance(value, str):
        return None
    return DEPRECATED_VERSIONS[endpoint].get(value)


def _raise_if_misconfigured(endpoint: TripoEndpoint) -> None:
    """Raise on any table misuse, so a bad edit fails loudly instead of shipping.

    Mirrors ``ModelAccessComponent``'s preconditions: every deprecated value must
    migrate to a current choice, no deprecated key may itself still be offered, and
    the default must be a current choice. Without this a mistyped replacement snaps
    the parameter to ``choices[0]`` on load, silently changing the model a saved
    workflow generates on.
    """
    choice_set = {version.value for version in versions_for(endpoint)}
    deprecated = DEPRECATED_VERSIONS[endpoint]

    problems = []
    invalid_values = sorted({canonical for canonical in deprecated.values() if canonical not in choice_set})
    if invalid_values:
        problems.append(f"value(s) not offered on this endpoint: {', '.join(repr(v) for v in invalid_values)}")
    colliding_keys = sorted(legacy for legacy in deprecated if legacy in choice_set)
    if colliding_keys:
        problems.append(f"key(s) already a current choice: {', '.join(repr(k) for k in colliding_keys)}")
    if problems:
        msg = f"Tripo {endpoint} DEPRECATED_VERSIONS is invalid: {'; '.join(problems)}."
        raise ValueError(msg)

    if DEFAULT_MODEL_VERSION not in choice_set:
        msg = (
            f"Tripo {endpoint} declares DEFAULT_MODEL_VERSION {DEFAULT_MODEL_VERSION!r}, which this "
            "endpoint does not offer. Point it at a current version -- a deprecated one belongs in "
            "DEPRECATED_VERSIONS, not the default."
        )
        raise ValueError(msg)


def badge_message(endpoint: TripoEndpoint) -> str:
    """The parameter badge describing every version this endpoint offers.

    Built from the version table so the badge cannot drift from the dropdown, or
    describe the same version differently on two nodes.
    """
    lines = [f"**{version.label}** (`{version.value}`): {version.subtitle}" for version in versions_for(endpoint)]
    lines.append(f"\n[Model docs]({_DOCS_URLS[endpoint]})")
    return "\n".join(lines)


def add_model_version_parameter(node: GriptapeProxyNode, endpoint: TripoEndpoint) -> ParameterString:
    """Add the shared ``model_version`` dropdown to a Tripo node.

    Installs the migration as a converter rather than in ``before_value_set``:
    ``set_parameter_value`` runs converters on every assignment path including
    workflow load, which passes ``skip_before_value_set=True`` and so is the one
    path a stored deprecated value would otherwise slip through untranslated.
    """
    _raise_if_misconfigured(endpoint)

    parameter = ParameterString(
        name="model_version",
        default_value=DEFAULT_MODEL_VERSION,
        tooltip="Tripo model version. See badge for details on what each version supports.",
        allow_output=False,
        traits={Options(choices=version_choices(endpoint))},
        ui_options={"display_name": "Model Version"},
    )
    parameter.set_badge(variant="info", title="Model Versions", message=badge_message(endpoint))
    node.add_parameter(parameter)

    # Must follow add_parameter; rows pushed before the parameter is registered are dropped.
    parameter.update_ui_options(
        {
            "data": dropdown_row_data(endpoint),
            "dropdown_row_subtitles": True,
        }
    )
    parameter.add_converter(lambda value: migrate_version(endpoint, value) or value)

    return parameter


TEXTURE_GROUP = "Texture"
GEOMETRY_GROUP = "Geometry"


def add_option_groups(node: GriptapeProxyNode) -> None:
    """Add the Texture and Geometry groups that the option parameters are placed in.

    Leave both expanded: the editor hides a group's header once none of its parameters
    are visible (v1.4 has none), but keeps the header of a collapsed group.
    """
    for name in (TEXTURE_GROUP, GEOMETRY_GROUP):
        node.add_node_element(ParameterGroup(name=name))


def in_group(parameter: Parameter, group_name: str) -> Parameter:
    """Place ``parameter`` in the named group when it is added to a node."""
    parameter.parent_element_name = group_name
    return parameter


def add_mesh_topology_parameters(node: GriptapeProxyNode) -> None:
    """Add the ``quad`` and ``face_limit`` parameters, hidden until a version supports them."""
    node.add_parameter(
        in_group(
            ParameterBool(
                name="quad",
                default_value=False,
                tooltip="Output a quad mesh instead of triangles (P2 only). Produces an FBX file instead of GLB.",
                allow_output=False,
                hide=True,
                ui_options={"display_name": "Quad Mesh"},
            ),
            GEOMETRY_GROUP,
        )
    )
    node.add_parameter(
        in_group(
            ParameterInt(
                name="face_limit",
                default_value=0,
                tooltip=(
                    "Maximum polycount for the output mesh. 0 lets Tripo decide. "
                    f"P2 triangle: {P2_FACE_LIMIT_MIN}-{P2_FACE_LIMIT_MAX_TRIANGLE}; "
                    f"P2 quad: {P2_FACE_LIMIT_MIN}-{P2_FACE_LIMIT_MAX_QUAD}."
                ),
                allow_output=False,
                hide=True,
                ui_options={"display_name": "Face Limit"},
            ),
            GEOMETRY_GROUP,
        )
    )


def update_mesh_topology_visibility(node: GriptapeProxyNode, endpoint: TripoEndpoint, model_version: str) -> None:
    for name, capability in (("quad", TripoCapability.QUAD), ("face_limit", TripoCapability.FACE_LIMIT)):
        if supports(endpoint, model_version, capability):
            node.show_parameter_by_name(name)
        else:
            node.hide_parameter_by_name(name)


def add_mesh_topology_fields(
    node: GriptapeProxyNode, endpoint: TripoEndpoint, model_version: str, payload: dict[str, Any]
) -> None:
    """Add ``quad`` and a non-zero ``face_limit`` to ``payload`` where the version supports them.

    Raises:
        ValueError: If ``face_limit`` is outside P2's documented range for the chosen topology.
    """
    quad = False
    if supports(endpoint, model_version, TripoCapability.QUAD):
        quad = bool(node.get_parameter_value("quad"))
        payload["quad"] = quad

    if not supports(endpoint, model_version, TripoCapability.FACE_LIMIT):
        return
    face_limit = int(node.get_parameter_value("face_limit") or 0)
    if not face_limit:
        return
    if model_version == P2_MODEL_VERSION:
        maximum = P2_FACE_LIMIT_MAX_QUAD if quad else P2_FACE_LIMIT_MAX_TRIANGLE
        if not P2_FACE_LIMIT_MIN <= face_limit <= maximum:
            topology = "quad" if quad else "triangle"
            msg = f"Face limit must be {P2_FACE_LIMIT_MIN}-{maximum} for P2 {topology} output, got {face_limit}."
            raise ValueError(msg)
    payload["face_limit"] = face_limit


DEFAULT_ORIENTATION = "default"
ORIENTATION_OPTIONS = [DEFAULT_ORIENTATION, "align_image"]

EXTREME_TEXTURE_QUALITY = "extreme"
TEXTURE_QUALITY_OPTIONS = ["standard", "detailed", EXTREME_TEXTURE_QUALITY]
TEXTURE_ALIGNMENT_OPTIONS = ["original_image", "geometry"]

GEOMETRY_QUALITY_OPTIONS = ["standard", "detailed"]
DEFAULT_GEOMETRY_QUALITY = "standard"

# -1 means random. A seed cannot be left empty: ParameterInt turns a cleared field into 0,
# which would then be sent as a real seed.
RANDOM_SEED = -1


@dataclass(frozen=True)
class _Option:
    """One optional request field, in one place: its group, the versions that take it, how to
    build its parameter, and what to send for a value.

    ``to_payload`` returns the value to send, or None to leave the field out. Tripo reads an
    omitted field as its default, so an option is only sent once it has been changed, which
    keeps a version that predates it from ever seeing the field. Options in the Texture group
    are also left out while ``texture`` is off.
    """

    name: str
    capability: TripoCapability
    group: str
    build: Callable[[], Parameter]
    to_payload: Callable[[Any], Any]


def _switch(name: str, label: str, capability: TripoCapability, group: str, tooltip: str) -> _Option:
    return _Option(
        name=name,
        capability=capability,
        group=group,
        build=lambda: ParameterBool(
            name=name,
            default_value=False,
            tooltip=tooltip,
            allow_output=False,
            hide=True,
            ui_options={"display_name": label},
        ),
        to_payload=lambda value: True if value else None,
    )


def _seed(name: str, label: str, group: str, tooltip: str) -> _Option:
    return _Option(
        name=name,
        capability=TripoCapability.SEED,
        group=group,
        build=lambda: ParameterInt(
            name=name,
            default_value=RANDOM_SEED,
            tooltip=tooltip,
            allow_output=False,
            hide=True,
            ui_options={"display_name": label},
        ),
        to_payload=lambda value: int(value) if value is not None and value != RANDOM_SEED else None,
    )


# In display order: the Texture group first, then Geometry. Keep the model seed and change the
# texture seed to re-texture the same mesh.
_OPTIONS: tuple[_Option, ...] = (
    _switch(
        "delight",
        "Delight",
        TripoCapability.DELIGHT,
        TEXTURE_GROUP,
        "Remove lighting and shadows baked into the texture.",
    ),
    _Option(
        name="orientation",
        capability=TripoCapability.ORIENTATION,
        group=TEXTURE_GROUP,
        build=lambda: ParameterString(
            name="orientation",
            default_value=DEFAULT_ORIENTATION,
            tooltip="'align_image' rotates the model to line up with the original image.",
            allow_output=False,
            hide=True,
            traits={Options(choices=ORIENTATION_OPTIONS)},
            ui_options={"display_name": "Orientation"},
        ),
        to_payload=lambda value: value if value and value != DEFAULT_ORIENTATION else None,
    ),
    _seed(
        "texture_seed",
        "Texture Seed",
        TEXTURE_GROUP,
        "Seed for the texture. -1 for random. Keep Model Seed fixed to re-texture the same mesh.",
    ),
    _switch(
        "smart_low_poly",
        "Smart Low Poly",
        TripoCapability.SMART_LOW_POLY,
        GEOMETRY_GROUP,
        "Clean, hand-built style topology with a low polygon count (costs more). Complex inputs may fail.",
    ),
    _switch(
        "generate_parts",
        "Generate Parts",
        TripoCapability.GENERATE_PARTS,
        GEOMETRY_GROUP,
        "Split the model into separate editable parts (costs more). Turn off Texture first. "
        "Smart Low Poly can't be combined with it.",
    ),
    _switch(
        "auto_size",
        "Auto Size",
        TripoCapability.AUTO_SIZE,
        GEOMETRY_GROUP,
        "Scale the model to its real-world size in meters.",
    ),
    _seed(
        "model_seed",
        "Model Seed",
        GEOMETRY_GROUP,
        "Seed for the shape. -1 for random. The same seed and input give the same mesh.",
    ),
)


def _options_in(group: str, endpoint: TripoEndpoint) -> list[_Option]:
    """The options of ``group`` this endpoint has a parameter for."""
    return [
        option for option in _OPTIONS if option.group == group and option.capability in _ENDPOINT_CAPABILITIES[endpoint]
    ]


def add_texture_parameters(node: GriptapeProxyNode, endpoint: TripoEndpoint) -> None:
    """Add the whole Texture group: ``texture``, ``pbr``, quality, alignment where the endpoint
    has a source image, and the texture options.

    Choices and defaults live here, so a change to them is made once for all three nodes.
    """
    node.add_parameter(
        in_group(
            ParameterBool(
                name="texture",
                default_value=True,
                tooltip="Generate surface textures (costs more when enabled)",
                allow_output=False,
                ui_options={"display_name": "Texture"},
            ),
            TEXTURE_GROUP,
        )
    )
    node.add_parameter(
        in_group(
            ParameterBool(
                name="pbr",
                default_value=True,
                tooltip="Produce a PBR material.",
                allow_output=False,
                ui_options={"display_name": "PBR"},
            ),
            TEXTURE_GROUP,
        )
    )
    node.add_parameter(
        in_group(
            ParameterString(
                name="texture_quality",
                default_value=DEFAULT_TEXTURE_QUALITY,
                tooltip="Texture quality. 'detailed' = HD textures, 'extreme' = 8K textures (both cost more).",
                allow_output=False,
                traits={Options(choices=TEXTURE_QUALITY_OPTIONS)},
                ui_options={"display_name": "Texture Quality"},
            ),
            TEXTURE_GROUP,
        )
    )
    if TripoCapability.TEXTURE_ALIGNMENT in _ENDPOINT_CAPABILITIES[endpoint]:
        node.add_parameter(
            in_group(
                ParameterString(
                    name="texture_alignment",
                    default_value=DEFAULT_TEXTURE_ALIGNMENT,
                    tooltip=(
                        "Whether to align textures to the original image or the generated geometry. "
                        "Only meaningful when texture is enabled."
                    ),
                    allow_output=False,
                    traits={Options(choices=TEXTURE_ALIGNMENT_OPTIONS)},
                    ui_options={"display_name": "Texture Alignment"},
                ),
                TEXTURE_GROUP,
            )
        )
    for option in _options_in(TEXTURE_GROUP, endpoint):
        node.add_parameter(in_group(option.build(), TEXTURE_GROUP))


def add_geometry_parameters(node: GriptapeProxyNode, endpoint: TripoEndpoint) -> None:
    """Add the whole Geometry group: ``geometry_quality``, ``quad``, ``face_limit`` and the geometry
    options, each hidden until a version supports it.

    Choices and defaults live here, so a change to them is made once for all three nodes.
    """
    node.add_parameter(
        in_group(
            ParameterString(
                name="geometry_quality",
                default_value=DEFAULT_GEOMETRY_QUALITY,
                tooltip="Geometry quality (H3 line only: H3.5, v3.1 and v3.0). 'detailed' costs more.",
                allow_output=False,
                traits={Options(choices=GEOMETRY_QUALITY_OPTIONS)},
                ui_options={"display_name": "Geometry Quality"},
            ),
            GEOMETRY_GROUP,
        )
    )
    add_mesh_topology_parameters(node)
    for option in _options_in(GEOMETRY_GROUP, endpoint):
        node.add_parameter(in_group(option.build(), GEOMETRY_GROUP))


def update_geometry_visibility(node: GriptapeProxyNode, endpoint: TripoEndpoint, model_version: str) -> None:
    """Show ``geometry_quality``, ``quad`` and ``face_limit`` where the version supports them."""
    _set_visible(node, "geometry_quality", visible=supports(endpoint, model_version, TripoCapability.GEOMETRY_QUALITY))
    update_mesh_topology_visibility(node, endpoint, model_version)


def add_geometry_fields(
    node: GriptapeProxyNode, endpoint: TripoEndpoint, model_version: str, payload: dict[str, Any]
) -> None:
    """Add ``geometry_quality``, ``quad`` and ``face_limit`` where the version supports them.

    Raises:
        ValueError: If ``face_limit`` is outside P2's documented range for the chosen topology.
    """
    if supports(endpoint, model_version, TripoCapability.GEOMETRY_QUALITY):
        payload["geometry_quality"] = node.get_parameter_value("geometry_quality") or DEFAULT_GEOMETRY_QUALITY
    add_mesh_topology_fields(node, endpoint, model_version, payload)


def _set_visible(node: GriptapeProxyNode, name: str, *, visible: bool) -> None:
    if visible:
        node.show_parameter_by_name(name)
    else:
        node.hide_parameter_by_name(name)


def _is_textured(node: GriptapeProxyNode, endpoint: TripoEndpoint, model_version: str) -> bool:
    return supports(endpoint, model_version, TripoCapability.TEXTURE) and bool(node.get_parameter_value("texture"))


def _texture_quality_choices(endpoint: TripoEndpoint, model_version: str) -> list[str]:
    extreme = supports(endpoint, model_version, TripoCapability.EXTREME_TEXTURE)
    return [choice for choice in TEXTURE_QUALITY_OPTIONS if extreme or choice != EXTREME_TEXTURE_QUALITY]


def _narrow_texture_quality(node: GriptapeProxyNode, endpoint: TripoEndpoint, model_version: str) -> None:
    """Offer only the ``texture_quality`` values this version accepts, resetting one it does not."""
    parameter = node.get_parameter_by_name("texture_quality")
    if parameter is None:
        return
    choices = _texture_quality_choices(endpoint, model_version)
    parameter.find_elements_by_type(Options)[0].choices = choices
    # A saved workflow replays ui_options into the stored dict, where "simple_dropdown" shadows the
    # trait's choices, so the key is written too (it also notifies the UI).
    parameter.update_ui_options_key("simple_dropdown", choices)
    if node.get_parameter_value("texture_quality") not in choices:
        node.set_parameter_value("texture_quality", DEFAULT_TEXTURE_QUALITY)


def update_texture_visibility(node: GriptapeProxyNode, endpoint: TripoEndpoint, model_version: str) -> None:
    """Show ``texture`` where the version has it, and ``pbr``, quality and alignment only while it is on."""
    _narrow_texture_quality(node, endpoint, model_version)
    textured = _is_textured(node, endpoint, model_version)
    _set_visible(node, "texture", visible=supports(endpoint, model_version, TripoCapability.TEXTURE))
    _set_visible(node, "pbr", visible=textured)
    _set_visible(node, "texture_quality", visible=textured)
    if TripoCapability.TEXTURE_ALIGNMENT in _ENDPOINT_CAPABILITIES[endpoint]:
        _set_visible(
            node,
            "texture_alignment",
            visible=textured and supports(endpoint, model_version, TripoCapability.TEXTURE_ALIGNMENT),
        )


DEFAULT_TEXTURE_QUALITY = "standard"
DEFAULT_TEXTURE_ALIGNMENT = "original_image"


def add_texture_fields(
    node: GriptapeProxyNode, endpoint: TripoEndpoint, model_version: str, payload: dict[str, Any]
) -> None:
    """Add ``texture``, ``pbr``, ``texture_quality`` and ``texture_alignment`` where the version has them.

    Tripo forces texture on whenever pbr is on, so pbr goes out off with texture. Quality and
    alignment only apply to a texture, so they are left out without one. This is the request side
    of ``update_texture_visibility``: both read ``_is_textured``.
    """
    textured = _is_textured(node, endpoint, model_version)
    if supports(endpoint, model_version, TripoCapability.TEXTURE):
        payload["texture"] = textured
        payload["pbr"] = textured and bool(node.get_parameter_value("pbr"))
    if not textured:
        return
    quality = node.get_parameter_value("texture_quality")
    payload["texture_quality"] = (
        quality if quality in _texture_quality_choices(endpoint, model_version) else DEFAULT_TEXTURE_QUALITY
    )
    if supports(endpoint, model_version, TripoCapability.TEXTURE_ALIGNMENT):
        payload["texture_alignment"] = node.get_parameter_value("texture_alignment") or DEFAULT_TEXTURE_ALIGNMENT


def update_generation_option_visibility(node: GriptapeProxyNode, endpoint: TripoEndpoint, model_version: str) -> None:
    textured = _is_textured(node, endpoint, model_version)
    for option in _OPTIONS:
        if option.capability in _ENDPOINT_CAPABILITIES[endpoint]:
            visible = supports(endpoint, model_version, option.capability) and (
                textured or option.group != TEXTURE_GROUP
            )
            _set_visible(node, option.name, visible=visible)


def add_generation_option_fields(
    node: GriptapeProxyNode, endpoint: TripoEndpoint, model_version: str, payload: dict[str, Any]
) -> None:
    """Add each option the version supports and the user changed from Tripo's default.

    Call this after ``texture`` is in ``payload``: the Texture group's options are left out
    without it, and ``generate_parts`` is checked against it.

    Raises:
        ValueError: If ``generate_parts`` is on with texture on, or with smart low poly.
    """
    textured = bool(payload.get("texture"))
    for option in _OPTIONS:
        if not supports(endpoint, model_version, option.capability):
            continue
        if option.group == TEXTURE_GROUP and not textured:
            continue
        value = option.to_payload(node.get_parameter_value(option.name))
        if value is not None:
            payload[option.name] = value

    if payload.get("generate_parts"):
        # Tripo rejects parts with texture on (code 1004) and silently drops them when smart
        # low poly is on, so say so here instead.
        if payload.get("smart_low_poly"):
            msg = "Smart Low Poly and Generate Parts can't be combined. Turn one of them off."
            raise ValueError(msg)
        if payload.get("texture"):
            msg = "Generate Parts needs Texture turned off."
            raise ValueError(msg)


# Tripo returns GLB normally and FBX when quad=true; the proxy states which in the
# hosted artifact's content type.
_MODEL_EXTENSIONS_BY_CONTENT_TYPE = {
    "model/vnd.fbx": "fbx",
    "model/gltf-binary": "glb",
}


def _model_extension(content_type: str | None) -> str:
    if not content_type:
        return "glb"
    return _MODEL_EXTENSIONS_BY_CONTENT_TYPE.get(content_type.split(";")[0].strip().lower(), "glb")


async def parse_tripo_task_result(node: GriptapeProxyNode, result_json: dict[str, Any], generation_id: str) -> None:
    """Save a completed Tripo task's mesh and preview image as project files.

    The proxy hosts both, the mesh first, so neither of Tripo's signed URLs (they
    expire within five minutes) is ever handed downstream. The task payload is still
    read for the credits Tripo charged:
        {"code": 0, "data": {"status": "success", "credits_consumed": 20.0, ...}}
    """
    try:
        model_artifact = await node._hosted_artifact(generation_id, kind=ArtifactKind.MODEL_3D)
        model_bytes = await node._download_artifact(model_artifact)
    except Exception as e:
        node._set_safe_defaults()
        node._set_status_results(
            was_successful=False,
            result_details=f"Tripo task completed but its 3D model could not be retrieved: {e}",
        )
        return

    extension = _model_extension(model_artifact.content_type)
    output_file_value = node.get_parameter_value("output_file") or f"tripo_model.{extension}"
    model_path = Path(output_file_value).with_suffix(f".{extension}")
    model_dest = ProjectFileDestination.from_situation(
        filename=str(model_path),
        situation="save_node_output",
        node_name=node.name,
    )
    saved_model = await model_dest.awrite_bytes(model_bytes)
    node.parameter_output_values["model_url"] = ThreeDUrlArtifact(
        value=saved_model.location,
        meta={"filename": saved_model.name, "format": extension},
    )

    # Tripo renders a preview for most task types but not all, so a missing one
    # leaves the model output standing rather than failing the node.
    try:
        preview_bytes = await node._load_generated_media(generation_id, kind=ArtifactKind.IMAGE)
    except Exception as e:
        logger.info("%s has no preview image to save: %s", node.name, e)
    else:
        preview_dest = ProjectFileDestination.from_situation(
            filename=str(model_path.with_suffix(".webp")),
            situation="save_node_output",
            node_name=node.name,
        )
        saved_preview = await preview_dest.awrite_bytes(preview_bytes)
        node.parameter_output_values["preview_image"] = ImageUrlArtifact(
            value=saved_preview.location,
            meta={"filename": saved_preview.name},
        )

    data = result_json.get("data") if isinstance(result_json, dict) else None
    consumed = (data.get("credits_consumed") or data.get("consumed_credit")) if isinstance(data, dict) else None
    detail = "3D model generated successfully."
    if consumed:
        detail += f" Tripo charged {consumed} credits."
    node._set_status_results(was_successful=True, result_details=detail)
