"""Regression coverage for `deprecated_values` tables losing entries during migration.

An audit found that several nodes' pre-existing deprecated-model tables (e.g.
`DEPRECATED_MODELS`, `MODEL_NAME_MAP`) were dropped, or dropped entries, when
their model dropdowns were migrated to store catalog keys via
`ModelAccessComponent`'s `deprecated_values=`. A saved workflow holding one of
those older values would silently snap to the dropdown's first choice on load
instead of migrating to its intended replacement.

These tests cover two things:

- Every node type that installs a model-access dropdown with a
  `deprecated_values` table: every legacy key it declares migrates, on
  assignment, to a canonical value that is actually one of the dropdown's
  offered choices.
- A fixed, real-world set of historical values (the ones this audit found
  missing) migrate correctly, checked against a small explicit table rather
  than each node's live one, so a future refactor that drops them again fails
  this test loudly instead of shrinking the set it's checked against.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest
from griptape_nodes.drivers.cloud_models import DEPRECATED_MODELS
from griptape_nodes.exe_types.param_components.model_access_component import ModelAccessComponent
from griptape_nodes.node_library.library_registry import LibraryRegistry
from griptape_nodes.traits.options import Options

from griptape_nodes_library.utils import cloud_legacy_models

if TYPE_CHECKING:
    from griptape_nodes.exe_types.core_types import Parameter
    from griptape_nodes.exe_types.node_types import BaseNode

LIBRARY_NAME = "Griptape Nodes Library"

# Every node type that installs a model-access dropdown with a `deprecated_values`
# table, discovered by constructing each node type declared in the library and
# checking for one. `TopazImageEnhance` is deliberately excluded: its `operation`
# dropdown is a plain switch (denoise / enhance / sharpen), not a license-gated
# model choice, so it never installs `ModelAccessComponent` (see
# `tests/unit/test_proxy_model_access.py::test_topaz_image_enhance_operation_has_no_model_access`).
NODE_TYPES_WITH_MODEL_ACCESS: list[str] = [
    "Agent",
    "AnthropicPrompt",
    "Askulator",
    "CoherePrompt",
    "DateAndTime",
    "DescribeImage",
    "ElevenLabsTextToSpeechGeneration",
    "EvaluateTextResult",
    "Flux2ImageGeneration",
    "FluxImageGeneration",
    "GenerateImage",
    "GoogleImageGeneration",
    "GriptapeCloudImage",
    "GriptapeCloudPrompt",
    "GrokImage",
    "GrokImageEdit",
    "GrokImageGeneration",
    "GrokPrompt",
    "GrokVideoEdit",
    "GrokVideoGeneration",
    "GroqPrompt",
    "KlingImageToVideoGeneration",
    "KlingOmniVideoGeneration",
    "KlingTextToVideoGeneration",
    "LTXAudioToVideoGeneration",
    "LTXImageToVideoGeneration",
    "LTXTextToVideoGeneration",
    "LTXVideoExtend",
    "LTXVideoRetake",
    "LTXVideoToVideoHDR",
    "MCPTaskNode",
    "MinimaxHailuoVideoGeneration",
    "NimPrompt",
    "OmnihumanSubjectDetection",
    "OmnihumanSubjectRecognition",
    "OmnihumanVideoGeneration",
    "OpenAiImage",
    "OpenAiImageGeneration",
    "QwenImageEdit",
    "QwenImageGeneration",
    "ScrapeWeb",
    "SearchWeb",
    "Seedance20VideoGeneration",
    "SeedanceVideoGeneration",
    "SeedreamImageGeneration",
    "SummarizeText",
    "TranscribeAudio",
    "Veo3VideoGeneration",
    "WanAnimateGeneration",
    "WanImageGeneration",
    "WanImageToVideoGeneration",
    "WanReferenceToVideoGeneration",
    "WanTextToVideoGeneration",
    "WorldLabsWorldGeneration",
]

# A fixed set of historical values this audit found missing from the nodes'
# migrated `deprecated_values` tables, keyed by node type. Checked separately
# from `NODE_TYPES_WITH_MODEL_ACCESS` (which reads each node's live table) so
# dropping one of these again fails this test rather than silently shrinking
# the set the parametrized test above checks against.
EXPLICIT_LEGACY_VALUES: dict[str, dict[str, str]] = {
    "AnthropicPrompt": {
        "claude-3-5-sonnet-20241022": "claude-sonnet-4-6",
        "claude-3-5-sonnet-20240620": "claude-sonnet-4-6",
        "claude-3-5-haiku-20241022": "claude-haiku-4-5",
        "claude-3-opus-20240229": "claude-opus-4-7",
        "claude-3-sonnet-20240229": "claude-sonnet-4-6",
        "claude-3-haiku-20240307": "claude-haiku-4-5",
        "claude-3-7-sonnet-20250219": "claude-sonnet-4-6",
        "claude-sonnet-4-20250514": "claude-sonnet-4-6",
        "claude-opus-4-20250514": "claude-opus-4-7",
        "claude-3-7-sonnet-latest": "claude-sonnet-4-6",
        "claude-3-5-sonnet-latest": "claude-sonnet-4-6",
        "claude-3-5-opus-latest": "claude-opus-4-7",
        "claude-3-5-haiku-latest": "claude-haiku-4-5",
    },
    "GriptapeCloudPrompt": {
        "claude-3-7-sonnet": "claude-sonnet-5",
        "claude-3-5-haiku": "claude-haiku-4-5",
        "claude-sonnet-4-20250514": "claude-sonnet-5",
        "amazon.titan-text-premier-v1": "claude-sonnet-5",
        "gpt-4.5-preview": "gpt-4.1",
        "o1-mini": "gpt-5-mini",
        "gemini-2.0-flash": "gemini-2.5-flash",
        "gemini-2.5-flash-preview-05-20": "gemini-2.5-flash",
        "gemini-2.5-pro-preview-06-05": "gemini-2.5-pro",
        "gemini-3-pro": "gemini-3.1-pro",
        "gemini-3-pro-preview": "gemini-3.1-pro",
        "o4-mini": "gpt-5-mini",
        "gtc_o4_mini": "gpt-5-mini",
        "gpt-5.2-chat": "gpt-5.2",
        "gtc_gpt_5_2_chat": "gpt-5.2",
        "gemini-3.5-flash": "gemini-3.6-flash",
        "gtc_gemini_3_5_flash": "gemini-3.6-flash",
        "o3": "gpt-5",
        "gtc_o3": "gpt-5",
        "o1": "gpt-5",
        "gtc_o1": "gpt-5",
        "o3-mini": "gpt-5-mini",
        "gtc_o3_mini": "gpt-5-mini",
    },
    "GriptapeCloudImage": {
        "dall-e-3": "gpt-image-2",
        "gpt-image-1-mini": "gpt-image-2",
        "gpt-image-1.5": "gpt-image-2",
        "gtc_gpt_image_1_mini": "gpt-image-2",
        "gtc_gpt_image_1_5": "gpt-image-2",
    },
    "GenerateImage": {
        "dall-e-3": "gpt-image-2",
        "gpt-image-1": "gpt-image-2",
        "gpt-image-1-mini": "gpt-image-2",
        "gpt-image-1.5": "gpt-image-2",
        "gtc_gpt_image_1_mini": "gpt-image-2",
        "gtc_gpt_image_1_5": "gpt-image-2",
    },
    "GrokImageGeneration": {
        "Grok 2 Image": "grok-imagine-image",
        "grok-2-image-1212": "grok-imagine-image",
    },
    "GrokImageEdit": {
        "Grok 2 Image": "grok-imagine-image",
        "grok-2-image-1212": "grok-imagine-image",
    },
    "SeedreamImageGeneration": {
        "Seedream 3.0 T2I": "seedream-5-0-260128",
        "seedream-3-0-t2i-250415": "seedream-5-0-260128",
        "Seedream 3.0 I2I": "seedream-5-0-260128",
        "seededit-3-0-i2i-250628": "seedream-5-0-260128",
        "seedream-4.5": "seedream-4-5-251128",
    },
    "GoogleImageGeneration": {
        "nano-banana-3-pro": "gemini-3-pro-image",
    },
    "KlingTextToVideoGeneration": {
        "Kling v1.6": "kling-v2-6",
        "Kling v2 Master": "kling-v2-6",
        "Kling v2.1 Master": "kling-v2-6",
        "gtc_kling_v1_6": "kling-v2-6",
        "gtc_kling_v2_master": "kling-v2-6",
        "gtc_kling_v2_1_master": "kling-v2-6",
        "kling-v1-6": "kling-v2-6",
        "kling-v2-master": "kling-v2-6",
        "kling-v2-1-master": "kling-v2-6",
        "kling-v1": "kling-v2-6",
    },
    "KlingImageToVideoGeneration": {
        "Kling v1": "kling-v2-6",
        "Kling v1.5": "kling-v2-6",
        "Kling v1.6": "kling-v2-6",
        "Kling v2 Master": "kling-v2-6",
        "Kling v2.1": "kling-v2-6",
        "Kling v2.1 Master": "kling-v2-6",
        "gtc_kling_v1": "kling-v2-6",
        "gtc_kling_v1_5": "kling-v2-6",
        "gtc_kling_v1_6": "kling-v2-6",
        "gtc_kling_v2_master": "kling-v2-6",
        "gtc_kling_v2_1": "kling-v2-6",
        "gtc_kling_v2_1_master": "kling-v2-6",
        "kling-v1": "kling-v2-6",
        "kling-v1-5": "kling-v2-6",
        "kling-v1-6": "kling-v2-6",
        "kling-v2-1": "kling-v2-6",
        "kling-v2-master": "kling-v2-6",
        "kling-v2-1-master": "kling-v2-6",
    },
    "OpenAiImageGeneration": {
        "GPT Image 1": "gpt-image-2",
        "GPT Image 1.5": "gpt-image-2",
        "gtc_gpt_image_1": "gpt-image-2",
        "gtc_gpt_image_1_5": "gpt-image-2",
        "gpt-image-1": "gpt-image-2",
        "gpt-image-1.5": "gpt-image-2",
    },
    "QwenImageGeneration": {
        "Qwen Image": "qwen-image-3.0",
        "Qwen Image Plus": "qwen-image-3.0",
        "gtc_qwen_image": "qwen-image-3.0",
        "gtc_qwen_image_plus": "qwen-image-3.0",
        "qwen-image": "qwen-image-3.0",
        "qwen-image-plus": "qwen-image-3.0",
    },
    "QwenImageEdit": {
        "Qwen Image Edit": "qwen-image-3.0",
        "Qwen Image Edit Plus": "qwen-image-3.0",
        "Qwen Image Edit Plus (2025-10-30)": "qwen-image-3.0",
        "gtc_qwen_image_edit": "qwen-image-3.0",
        "gtc_qwen_image_edit_plus": "qwen-image-3.0",
        "gtc_qwen_image_edit_plus_2025_10_30": "qwen-image-3.0",
        "qwen-image-edit": "qwen-image-3.0",
        "qwen-image-edit-plus": "qwen-image-3.0",
        "qwen-image-edit-plus-2025-10-30": "qwen-image-3.0",
    },
}


def _create_node(node_type: str) -> BaseNode:
    """Create a node through the library so its metadata carries `library` / `node_type`.

    The engine's model-access query reads those two metadata keys to resolve a
    node's declared models; a bare `NodeClass(name=...)` construction does not
    set them and would leave the dropdown undecorated. Mirrors
    `tests/unit/test_proxy_model_access.py::_create_node`.
    """
    library = LibraryRegistry.get_library(name=LIBRARY_NAME)
    return library.create_node(node_type=node_type, name=node_type)


def _model_access_component(node: BaseNode) -> ModelAccessComponent:
    """Resolve the node's `ModelAccessComponent`.

    Every node that installs a model-access dropdown assigns the
    `ModelAccessComponent` to `node._model_access` directly. Cast to `Any`
    since `_model_access` isn't part of `BaseNode`'s declared surface, and its
    type differs across the node's many possible base classes.
    """
    return cast("Any", node)._model_access


def _offered_choice_names(parameter: Parameter) -> set[str]:
    """The dropdown's currently offered rows, i.e. `model_choices`, not `deprecated_values`.

    `ModelAccessComponent._build_ui_options` builds `ui_options["data"]` from
    `model_choices` alone, so this is the set a migrated legacy value must land in.
    """
    return {row["name"] for row in parameter.ui_options["data"]}


@pytest.mark.parametrize("node_type", NODE_TYPES_WITH_MODEL_ACCESS)
def test_every_legacy_value_migrates_to_an_offered_choice(node_type: str) -> None:
    node = _create_node(node_type)
    component = _model_access_component(node)
    assert component is not None, f"{node_type} does not install a model-access dropdown"

    deprecated_values = cast("Any", component)._deprecated_values
    assert deprecated_values, f"{node_type} declares no deprecated_values to check"

    parameter = cast("Any", component)._parameter
    offered_names = _offered_choice_names(parameter)

    for legacy_value, canonical_value in deprecated_values.items():
        node.set_parameter_value(parameter.name, legacy_value)
        migrated = node.get_parameter_value(parameter.name)
        assert migrated == canonical_value, (
            f"{node_type}: legacy value {legacy_value!r} migrated to {migrated!r}, expected {canonical_value!r}"
        )
        assert canonical_value in offered_names, (
            f"{node_type}: migration target {canonical_value!r} for legacy value {legacy_value!r} "
            "is not one of the dropdown's offered choices"
        )


@pytest.mark.parametrize("node_type", sorted(EXPLICIT_LEGACY_VALUES))
def test_specific_historical_values_migrate(node_type: str) -> None:
    """Guards the exact set of legacy values this audit found dropped during migration.

    Checked against the hardcoded `EXPLICIT_LEGACY_VALUES` above rather than
    each node's live `deprecated_values` table (as
    `test_every_legacy_value_migrates_to_an_offered_choice` does), so removing
    one of these entries from a node's table fails this test instead of just
    shrinking what the parametrized test iterates over.
    """
    node = _create_node(node_type)
    component = _model_access_component(node)
    assert component is not None, f"{node_type} does not install a model-access dropdown"

    parameter = cast("Any", component)._parameter
    offered_names = _offered_choice_names(parameter)

    for legacy_value, canonical_value in EXPLICIT_LEGACY_VALUES[node_type].items():
        node.set_parameter_value(parameter.name, legacy_value)
        migrated = node.get_parameter_value(parameter.name)
        assert migrated == canonical_value, (
            f"{node_type}: legacy value {legacy_value!r} migrated to {migrated!r}, expected {canonical_value!r}"
        )
        assert canonical_value in offered_names


@pytest.mark.parametrize(
    ("node_type", "saved_model"),
    [
        ("AnthropicPrompt", "claude-haiku-4-5-20251001"),
        ("AnthropicPrompt", "claude-opus-4-6"),
        ("CoherePrompt", "command-r-plus"),
    ],
)
def test_unlisted_model_the_provider_still_serves_is_kept(node_type: str, saved_model: str) -> None:
    node = _create_node(node_type)

    node.set_parameter_value("model", saved_model)

    assert node.get_parameter_value("model") == saved_model


@pytest.mark.parametrize("saved_model", ["kling-v1", "kling-v1-5", "kling-v2-1"])
def test_kling_image_retired_model_repairs_saved_dropdown(saved_model: str) -> None:
    node = _create_node("KlingImageToVideoGeneration")
    parameter = node.get_parameter_by_name("model_name")
    assert parameter is not None
    live_models = ["kling-4.0", "kling-4.0-flash", "kling-v3", "kling-v2-6", "kling-v2-5-turbo"]
    initial_choices = list(parameter.find_elements_by_type(Options)[0].choices)

    # A saved workflow restores options after node construction, before the value.
    parameter.ui_options = {
        **parameter.ui_options,
        "simple_dropdown": [saved_model, "kling-v2-6"],
        "data": [{"name": saved_model}, {"name": "kling-v2-6"}],
    }
    node.set_parameter_value("model_name", saved_model)

    assert node.get_parameter_value("model_name") == "kling-v2-6"
    assert [row["name"] for row in parameter.ui_options["data"]] == live_models
    assert parameter.ui_options["simple_dropdown"] == initial_choices
    assert parameter.find_elements_by_type(Options)[0].choices == initial_choices
    assert len(parameter.find_elements_by_type(Options)) == 1


@pytest.mark.parametrize("node_type", ["Agent", "GriptapeCloudPrompt"])
def test_every_engine_retirement_of_a_cloud_model_migrates(node_type: str) -> None:
    """A saved value the installed engine retires migrates to the model the engine names.

    The engine retires a model by moving it to `DEPRECATED_MODELS`; a saved workflow holding
    that model only migrates if the library's table carries it too.
    """
    node = _create_node(node_type)
    component = _model_access_component(node)
    parameter = cast("Any", component)._parameter
    offered_names = _offered_choice_names(parameter)

    for retired, replacement in DEPRECATED_MODELS.items():
        current = cloud_legacy_models._current(replacement)
        if current not in offered_names:
            continue
        node.set_parameter_value(parameter.name, retired)
        assert node.get_parameter_value(parameter.name) == current, (
            f"{node_type}: the engine retires {retired!r} for {current!r}, but the library's table doesn't migrate it"
        )


def test_a_target_the_engine_retires_follows_its_replacement(monkeypatch: pytest.MonkeyPatch) -> None:
    """A target the engine retires before the table is updated moves to the engine's replacement."""
    monkeypatch.setitem(DEPRECATED_MODELS, "gpt-5", "gpt-5.2")
    monkeypatch.setitem(DEPRECATED_MODELS, "gpt-5.2", "gpt-5.5")

    assert cloud_legacy_models._current("gpt-5") == "gpt-5.5"
    assert cloud_legacy_models._current("gpt-5.5") == "gpt-5.5"


def test_a_cycle_in_the_engine_retirements_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(DEPRECATED_MODELS, "gpt-5", "gpt-5.2")
    monkeypatch.setitem(DEPRECATED_MODELS, "gpt-5.2", "gpt-5")

    with pytest.raises(ValueError, match="cycle"):
        cloud_legacy_models._current("gpt-5")
