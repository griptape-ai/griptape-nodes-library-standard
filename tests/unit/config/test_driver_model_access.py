"""Tests that the config driver nodes wire their model dropdown through
``ModelAccessComponent``.

Every prompt/image driver node under ``griptape_nodes_library/config`` offers
its model list via ``BaseDriver._install_model_access``, which hands the
node's ``model`` parameter to a ``ModelAccessComponent``: the component owns
the ``Options`` + refresh ``Button`` traits, decorates each row with the
caller's license entitlement, and gates ``process()`` against the current
policy. These tests cover that wiring and the runtime gate across every node
that installs it; the component's own behavior is covered in the engine test
suite.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest
from griptape_nodes.exe_types.param_components.model_access_component import ModelAccessComponent
from griptape_nodes.node_library.library_registry import LibraryRegistry
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes
from griptape_nodes.retained_mode.managers.authorization_checkpoint import (
    AuthorizationCheckpoint,
    CheckpointAction,
    CheckpointDenial,
    CheckpointFailure,
)
from griptape_nodes.traits.button import Button
from griptape_nodes.traits.options import Options

from griptape_nodes_library.config.base_driver import BaseDriver
from griptape_nodes_library.utils.node_error_utils import MissingSecretError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from griptape_nodes.exe_types.node_types import BaseNode

LIBRARY_NAME = "Griptape Nodes Library"

type AuthorizationHook = Callable[[AuthorizationCheckpoint], CheckpointDenial | None]

# (node type, catalog model id to deny, provider model id the dropdown offers for
# it). The dropdown stores the provider id, so the row the denial decorates is
# named by that id, while the license-policy hook still keys on the catalog id
# it gates on. The denied id is deliberately not the node's default everywhere
# it can be, so the ModelAccessComponent constructor's default-relocation logic
# (which moves the stored value off a denied default) never fires and can't
# confuse these assertions. GrokImage declares exactly one model, so its only
# choice is necessarily also its default.
NODE_MODEL_CASES: list[tuple[str, str, str]] = [
    ("AmazonBedrockPrompt", "bedrock_claude_haiku_4_5", "us.anthropic.claude-haiku-4-5-20251001-v1:0"),
    ("AnthropicPrompt", "gtc_claude_haiku_4_5", "claude-haiku-4-5"),
    ("CoherePrompt", "cohere_command_r7b_12_2024", "command-r7b-12-2024"),
    # `gtc_claude_sonnet_4_6` is AnthropicPrompt's catalog id, not one this node
    # declares, and `claude-sonnet-4-6` is a legacy value the component migrates to
    # `claude-sonnet-5` on assignment. Deny a model this node actually offers.
    ("GriptapeCloudPrompt", "gtc_claude_haiku_4_5", "claude-haiku-4-5"),
    ("GrokPrompt", "xai_grok_4_3", "grok-4.3"),
    ("GroqPrompt", "groq_llama_3_3_70b_versatile", "llama-3.3-70b-versatile"),
    ("NimPrompt", "nim_nemotron_3_5_lightning_30b_a3b", "nvidia/nemotron-3.5-lightning-30b-a3b"),
    ("GriptapeCloudImage", "gtc_gpt_image_2", "gpt-image-2"),
    ("GrokImage", "xai_grok_2_image_1212", "grok-2-image-1212"),  # GrokImage's only declared model
    ("OpenAiImage", "openai_dall_e_3", "dall-e-3"),
]


def _create_node(node_type: str) -> BaseNode:
    """Create a node through the library so its metadata carries `library` / `node_type`.

    The engine's model-access query reads those two metadata keys to resolve a
    node's declared models; a bare `NodeClass(name=...)` construction does not
    set them and would leave the dropdown undecorated.
    """
    library = LibraryRegistry.get_library(name=LIBRARY_NAME)
    return library.create_node(node_type=node_type, name=node_type)


def _deny_hook(action: CheckpointAction, subject_id: str) -> AuthorizationHook:
    """Build a hook that denies one action against one catalog model id, else allows."""

    def hook(checkpoint: AuthorizationCheckpoint) -> CheckpointDenial | None:
        if checkpoint.action == action and checkpoint.subject_id == subject_id:
            return CheckpointDenial(failures=(CheckpointFailure(detail="denied for test"),))
        return None

    return hook


@pytest.fixture
def authorization_hook() -> Iterator[Callable[[AuthorizationHook], None]]:
    """Register an authorization hook for the test, guaranteed removed afterward."""
    registered: list[AuthorizationHook] = []

    def register(hook: AuthorizationHook) -> None:
        GriptapeNodes.EventManager().add_authorization_hook(hook)
        registered.append(hook)

    try:
        yield register
    finally:
        for hook in registered:
            GriptapeNodes.EventManager().remove_authorization_hook(hook)


@pytest.mark.parametrize("node_type", [case[0] for case in NODE_MODEL_CASES])
def test_model_param_wired_to_model_access_component(node_type: str) -> None:
    node = cast("BaseDriver", _create_node(node_type))

    assert node._model_access is not None
    assert isinstance(node._model_access, ModelAccessComponent)

    model_param = node.get_parameter_by_name("model")
    assert model_param is not None
    # The component installs the Options dropdown and a refresh Button.
    assert model_param.find_elements_by_type(Options)
    assert model_param.find_elements_by_type(Button)
    # Per-row decoration the frontend uses to flag denied models.
    ui_options = model_param.ui_options
    assert ui_options.get("dropdown_row_icons") is True
    assert ui_options.get("dropdown_row_subtitles") is True
    assert isinstance(ui_options.get("data"), list)
    assert ui_options["data"]


@pytest.mark.parametrize(("node_type", "denied_catalog_id", "denied_provider_id"), NODE_MODEL_CASES)
def test_denied_model_row_carries_denial_icon(
    node_type: str,
    denied_catalog_id: str,
    denied_provider_id: str,
    authorization_hook: Callable[[AuthorizationHook], None],
) -> None:
    # Registered before construction so the component's constructor-time snapshot
    # already carries the denial, and decorates the row on the first build.
    authorization_hook(_deny_hook(CheckpointAction.OFFER_MODEL, denied_catalog_id))
    node = _create_node(node_type)

    model_param = node.get_parameter_by_name("model")
    assert model_param is not None
    data = model_param.ui_options["data"]
    assert data

    for row in data:
        if row["name"] == denied_provider_id:
            assert row.get("icon") == "shield-off"
        else:
            assert row.get("icon") is None


@pytest.mark.parametrize(("node_type", "denied_catalog_id", "denied_provider_id"), NODE_MODEL_CASES)
def test_process_raises_when_selected_model_is_denied(
    node_type: str,
    denied_catalog_id: str,
    denied_provider_id: str,
    authorization_hook: Callable[[AuthorizationHook], None],
) -> None:
    """A denied model must not reach a downstream node as a driver.

    Construct the node BEFORE registering the deny hook, so the component's
    constructor-time snapshot is clean and doesn't relocate the stored value
    off the about-to-be-denied selection.
    """
    node = _create_node(node_type)
    authorization_hook(_deny_hook(CheckpointAction.OFFER_MODEL, denied_catalog_id))
    node.set_parameter_value("model", denied_provider_id)

    with pytest.raises(RuntimeError, match="is not permitted"):
        node.process()


@pytest.mark.parametrize(("node_type", "denied_catalog_id", "denied_provider_id"), NODE_MODEL_CASES)
def test_validation_reports_denial_instead_of_missing_api_key(
    node_type: str,
    denied_catalog_id: str,
    denied_provider_id: str,
    authorization_hook: Callable[[AuthorizationHook], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A denied model outranks a missing key during validation.

    Every secret reads as empty here, so the key check would fire if validation
    reached it. It must not: telling someone to go obtain a key for a model their
    license forbids sends them off to solve the wrong problem. Construct the node
    BEFORE registering the deny hook, so the component's constructor-time snapshot
    is clean and doesn't relocate the stored value off the about-to-be-denied
    selection.
    """
    monkeypatch.setattr(GriptapeNodes.SecretsManager(), "get_secret", lambda *args, **kwargs: "")  # noqa: ARG005
    node = _create_node(node_type)
    authorization_hook(_deny_hook(CheckpointAction.OFFER_MODEL, denied_catalog_id))
    node.set_parameter_value("model", denied_provider_id)

    exceptions = node.validate_before_workflow_run()

    assert exceptions is not None
    assert any(isinstance(exception, RuntimeError) and "is not permitted" in str(exception) for exception in exceptions)
    assert not any(isinstance(exception, MissingSecretError) for exception in exceptions)


def test_allowlist_refuses_a_typed_model_it_does_not_name(
    authorization_hook: Callable[[AuthorizationHook], None],
) -> None:
    def allow_only_haiku(checkpoint: AuthorizationCheckpoint) -> CheckpointDenial | None:
        if checkpoint.subject_id == "gtc_claude_haiku_4_5":
            return None
        return CheckpointDenial(failures=(CheckpointFailure(detail="not on the allowlist"),))

    node = _create_node("AnthropicPrompt")
    authorization_hook(allow_only_haiku)
    node.set_parameter_value("model", "claude-typed")

    with pytest.raises(RuntimeError, match="'claude-typed' is not permitted"):
        node.process()


def test_provider_rule_covers_a_typed_model(authorization_hook: Callable[[AuthorizationHook], None]) -> None:
    def deny_anthropic(checkpoint: AuthorizationCheckpoint) -> CheckpointDenial | None:
        if checkpoint.attributes.get("provider_id") == "anthropic":
            return CheckpointDenial(failures=(CheckpointFailure(detail="provider blocked"),))
        return None

    node = _create_node("AnthropicPrompt")
    authorization_hook(deny_anthropic)
    node.set_parameter_value("model", "claude-typed")

    with pytest.raises(RuntimeError, match="'claude-typed' is not permitted"):
        node.process()


def test_validation_does_not_report_an_unrelated_error_as_a_denial(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bug inside the component surfaces as a bug, not as a license denial.

    Validation asks the component for the denial rather than catching the
    `RuntimeError` `raise_if_selection_denied` throws, so an unrelated
    `RuntimeError` raised while evaluating policy propagates instead of being
    reported to the artist as "this model is not permitted".
    """
    node = cast("BaseDriver", _create_node("AnthropicPrompt"))
    assert node._model_access is not None

    def explode() -> None:
        msg = "engine exploded"
        raise RuntimeError(msg)

    monkeypatch.setattr(node._model_access, "selection_denial_message", explode)

    with pytest.raises(RuntimeError, match="engine exploded"):
        node.validate_before_workflow_run()
