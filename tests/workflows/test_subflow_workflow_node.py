"""Run the nested-subflow integration workflows, registering the workflows they reference first."""

from collections.abc import Callable
from pathlib import Path

import pytest
from griptape_nodes.bootstrap.workflow_executors.local_workflow_executor import LocalWorkflowExecutor
from griptape_nodes.retained_mode.engine import Engine
from griptape_nodes.retained_mode.events.workflow_events import (
    LoadWorkflowMetadata,
    LoadWorkflowMetadataResultSuccess,
    RegisterWorkflowRequest,
    RegisterWorkflowResultSuccess,
)
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes

LIBRARY_ROOT = Path(__file__).parents[2]
WORKSPACE_ENV_VAR = "GTN_CONFIG_WORKSPACE_DIRECTORY"

# (outer workflow file, stems of the workflows it references, which sit beside it)
SUBFLOW_CASES = [
    # The inner's output must still reach the outer when the inner's Start/End Flow nodes are
    # renamed on a name collision with the outer's own.
    pytest.param(
        "assert_subflow_echoes_input.py",
        ("subflow_inner_echo",),
        id="subflow_echoes_input",
    ),
    # Workflows serialised before subflows were transient must still load and run, with no
    # duplicate import or recursion, and no cross-binding between branches a and b.
    pytest.param(
        "assert_legacy_nested_subflows_echo_each_branch.py",
        ("subflow_inner_echo", "subflow_middle_echo_legacy"),
        id="legacy_nested_subflows_echo_each_branch",
    ),
]


@pytest.mark.parametrize(("outer_workflow", "referenced_stems"), SUBFLOW_CASES)
@pytest.mark.asyncio
async def test_subflow_workflow_runs(
    outer_workflow: str,
    referenced_stems: tuple[str, ...],
    workflow_executor: LocalWorkflowExecutor,
    isolated_workflow_path: Callable[[str | Path], Path],
    griptape_nodes: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-point the workspace at the isolated copy, register the referenced workflows, run the outer."""
    workflow_copy = isolated_workflow_path(LIBRARY_ROOT / "tests" / "integration" / outer_workflow)

    # The engine keys a workflow by its workspace-relative path, and the serialised workflows refer
    # to their subflows by bare stem, so the copies must sit at the workspace root.
    # `isolated_workflow_path` copies all of tests/integration/, so the referenced workflows sit
    # beside the outer one in `workflow_copy.parent`.
    monkeypatch.setenv(WORKSPACE_ENV_VAR, str(workflow_copy.parent))
    monkeypatch.setattr(griptape_nodes.ConfigManager(), "workspace_path", workflow_copy.parent)

    for stem in referenced_stems:
        await _register_referenced_workflow(workflow_copy.parent, stem)
    await workflow_executor.arun(workflow_name="main", flow_input={}, workflow_path=str(workflow_copy))


async def _register_referenced_workflow(workflow_directory: Path, stem: str) -> None:
    """Register a co-located workflow under the key the engine derives from its path."""
    workflow_file = workflow_directory / f"{stem}.py"
    metadata_result = await GriptapeNodes.ahandle_request(LoadWorkflowMetadata(file_name=str(workflow_file)))
    assert isinstance(metadata_result, LoadWorkflowMetadataResultSuccess), (
        f"Could not load metadata for '{workflow_file}': {metadata_result.result_details}"
    )
    result = await GriptapeNodes.ahandle_request(
        RegisterWorkflowRequest(metadata=metadata_result.metadata, file_name=str(workflow_file))
    )
    assert isinstance(result, RegisterWorkflowResultSuccess), f"Could not register '{workflow_file}': {result}"
    assert result.workflow_name == stem, (
        f"'{workflow_file}' registered as '{result.workflow_name}', but the outer workflow refers to it as '{stem}'"
    )
