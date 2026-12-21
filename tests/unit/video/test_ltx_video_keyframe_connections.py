"""Keyframe lists read through real engine connections, not stubs: what each wiring hands the node."""

from __future__ import annotations

import typing

import pytest
from griptape_nodes.exe_types import core_types
from griptape_nodes.retained_mode.engine import Engine
from griptape_nodes.retained_mode.events.connection_events import CreateConnectionRequest
from griptape_nodes.retained_mode.events.execution_events import ResolveNodeRequest
from griptape_nodes.retained_mode.events.flow_events import CreateFlowRequest
from griptape_nodes.retained_mode.events.node_events import CreateNodeRequest
from griptape_nodes.retained_mode.events.parameter_events import AddParameterToNodeRequest, SetParameterValueRequest

from griptape_nodes_library.video import ltx_video_keyframes

TIMES = "keyframe_times"


@pytest.fixture
def engine(griptape_nodes: Engine) -> Engine:
    griptape_nodes.context_manager.push_workflow(workflow_name="keyframe_connections")
    griptape_nodes.handle_request(
        CreateFlowRequest(parent_flow_name=None, flow_name="ControlFlow_1", set_as_new_context=True)
    )
    return griptape_nodes


def _ok(result: object) -> object:
    assert result.succeeded(), result.result_details  # type: ignore[attr-defined]
    return result


def _node(engine: Engine, node_type: str, name: str, **values: object) -> typing.Any:
    _ok(engine.handle_request(CreateNodeRequest(node_type=node_type, node_name=name)))
    for parameter_name, value in values.items():
        _ok(engine.handle_request(SetParameterValueRequest(node_name=name, parameter_name=parameter_name, value=value)))
    return engine.node_manager.get_node_by_name(name)


def _wire_list(engine: Engine, name: str, items: list[float], target: str) -> None:
    _node(engine, "CreateFloatList", name, items=items)
    _ok(
        engine.handle_request(
            CreateConnectionRequest(
                source_node_name=name,
                source_parameter_name="output",
                target_node_name="L2R",
                target_parameter_name=target,
            )
        )
    )
    _ok(engine.handle_request(ResolveNodeRequest(node_name=name)))


def _add_row(engine: Engine, value: object = None) -> str:
    row = _ok(engine.handle_request(AddParameterToNodeRequest(node_name="L2R", parent_container_name=TIMES)))
    name = row.parameter_name  # type: ignore[attr-defined]
    if value is not None:
        _ok(engine.handle_request(SetParameterValueRequest(node_name="L2R", parameter_name=name, value=value)))
    return name


def test_a_list_wired_to_the_list_is_read_whole(engine: Engine) -> None:
    node = _node(engine, "LTXVideoLayoutToRender", "L2R")
    _wire_list(engine, "Times", [0.0, 1.0], TIMES)

    assert ltx_video_keyframes.keyframe_rows(node, TIMES) == [0.0, 1.0]


def test_a_whitespace_row_beside_a_connected_list_is_not_a_third_time(engine: Engine) -> None:
    # The engine appends the rows to the connected list and keeps a whitespace-only one as an item.
    node = _node(engine, "LTXVideoLayoutToRender", "L2R")
    _wire_list(engine, "Times", [0.0, 1.0], TIMES)
    _add_row(engine, "  ")
    assert node.get_parameter_value(TIMES) == [0.0, 1.0, "  "]

    assert ltx_video_keyframes.keyframe_rows(node, TIMES) == [0.0, 1.0]


def test_a_row_wired_to_a_list_is_expanded_in_place_and_blank_rows_keep_their_place(engine: Engine) -> None:
    node = _node(engine, "LTXVideoLayoutToRender", "L2R")
    _add_row(engine)
    wired = _add_row(engine)
    _add_row(engine, 3.0)
    _node(engine, "CreateFloatList", "Times", items=[0.0, 1.0])
    _ok(
        engine.handle_request(
            CreateConnectionRequest(
                source_node_name="Times",
                source_parameter_name="output",
                target_node_name="L2R",
                target_parameter_name=wired,
            )
        )
    )
    _ok(engine.handle_request(ResolveNodeRequest(node_name="Times")))

    rows = ltx_video_keyframes.keyframe_rows(node, TIMES)

    assert ltx_video_keyframes.is_blank(rows[0])
    assert rows[1:] == [0.0, 1.0, 3.0]


def test_a_connected_list_with_a_row_set_by_hand_is_refused(engine: Engine) -> None:
    node = _node(engine, "LTXVideoLayoutToRender", "L2R")
    _wire_list(engine, "Times", [0.0, 1.0], TIMES)
    _add_row(engine, 2.0)

    with pytest.raises(core_types.NodeError, match="has a list connected to it and rows set by hand"):
        ltx_video_keyframes.keyframe_rows(node, TIMES)


def test_a_single_value_on_the_list_itself_is_refused_not_read_as_no_entries(engine: Engine) -> None:
    # The pinned engine refuses to connect a scalar to a list, or to set one. This guards a list that holds one
    # by another route (a saved workflow, or an engine that allows it), which used to read as an empty list
    # and so as a default time of 0.0 for a single still.
    node = _node(engine, "LTXVideoLayoutToRender", "L2R")
    node.parameter_values[TIMES] = 1.25

    with pytest.raises(core_types.NodeError, match=r"'keyframe times' holds a single value \(1.25\)"):
        ltx_video_keyframes.keyframe_rows(node, TIMES)
