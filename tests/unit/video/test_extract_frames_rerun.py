"""Regression tests for ExtractFrames re-running on every downstream run.

Before each workflow run, the engine unresolves any node with a parameter value that looks like
a workflow variable (``\\{[A-Za-z_]``). The default directory ``{outputs}/frames_v{###}`` matched,
so ExtractFrames re-ran and wrote a new version folder every time a downstream node ran.
"""

from __future__ import annotations

import pytest
from griptape_nodes.exe_types.node_types import BaseNode, NodeResolutionState
from griptape_nodes.retained_mode.events.flow_events import CreateFlowRequest
from griptape_nodes.retained_mode.events.node_events import CreateNodeRequest
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes

pytestmark = pytest.mark.usefixtures("open_workflow")


def _resolved_node() -> BaseNode:
    """An ExtractFrames the engine built, so it belongs to the open workflow its checks run against."""
    result = GriptapeNodes.handle_request(CreateFlowRequest(parent_flow_name=None, flow_name="TestFlow"))
    assert result.succeeded(), result.result_details
    result = GriptapeNodes.handle_request(CreateNodeRequest(node_type="ExtractFrames", node_name="test_extract_frames"))
    assert result.succeeded(), result.result_details
    node = GriptapeNodes.ObjectManager().attempt_get_object_by_name("test_extract_frames")
    assert isinstance(node, BaseNode)
    node.state = NodeResolutionState.RESOLVED
    return node


@pytest.mark.parametrize(
    "directory",
    [
        "{outputs}/shots/frames_v{###}",
        "{outputs}/frames",
    ],
)
def test_macro_directory_stays_resolved_before_workflow_run(directory: str) -> None:
    node = _resolved_node()
    node.set_parameter_value("directory", directory)

    node.validate_before_workflow_run()

    assert node.state == NodeResolutionState.RESOLVED


def test_macro_in_substitutable_parameter_still_unresolves() -> None:
    """Confirms the engine check is active here, so the test above is meaningful."""
    node = _resolved_node()
    node.set_parameter_value("file_prefix", "{outputs}")

    node.validate_before_workflow_run()

    assert node.state == NodeResolutionState.UNRESOLVED
