"""Tests for the Create Dictionary node."""

import pytest
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes

from griptape_nodes_library.dict.create_dict import Dictionary
from griptape_nodes_library.lists.create_list import CreateList
from griptape_nodes_library.lists.split_text import SplitText


class TestDictionaryKeysInput:
    @pytest.fixture
    def node(self, griptape_nodes: GriptapeNodes) -> Dictionary:  # noqa: ARG002
        return Dictionary(name="test_create_dict")

    @pytest.mark.parametrize("source_type", ["list", "list[str]"])
    def test_keys_accepts_list_types(self, node: Dictionary, source_type: str) -> None:
        keys = node.get_parameter_by_name("keys")
        assert keys is not None
        assert keys.is_incoming_type_allowed(source_type)

    def test_keys_accepts_split_text_output(self, node: Dictionary, griptape_nodes: GriptapeNodes) -> None:  # noqa: ARG002
        output = SplitText(name="test_split_text").get_parameter_by_name("output")
        keys = node.get_parameter_by_name("keys")
        assert output is not None
        assert keys is not None
        assert keys.is_incoming_type_allowed(output.output_type)

    def test_keys_accepts_create_list_output(self, node: Dictionary, griptape_nodes: GriptapeNodes) -> None:  # noqa: ARG002
        output = CreateList(name="test_create_list").get_parameter_by_name("output")
        keys = node.get_parameter_by_name("keys")
        assert output is not None
        assert keys is not None
        assert keys.is_incoming_type_allowed(output.output_type)

    def test_list_keys_build_dictionary(self, node: Dictionary) -> None:
        node.set_parameter_value("keys", ["a", "b", "c"])
        node.set_parameter_value("values", [1, 2, 3])
        node.process()

        assert node.parameter_output_values["dict"] == {"a": 1, "b": 2, "c": 3}
