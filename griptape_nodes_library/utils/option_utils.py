"""Helpers for parameters whose dropdown choices depend on other settings."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from griptape_nodes.traits.options import Options

if TYPE_CHECKING:
    from griptape_nodes.exe_types.node_types import BaseNode

logger = logging.getLogger("griptape_nodes")


def restrict_option_choices(node: BaseNode, parameter_name: str, choices: list[Any], *, fallback: Any) -> None:
    """Narrow a parameter's Options to the accepted values, coercing an invalid current value."""
    parameter = node.get_parameter_by_name(parameter_name)
    if parameter is None:
        return

    options_traits = parameter.find_elements_by_type(Options)
    if not options_traits:
        return
    options_traits[0].choices = choices
    # A saved workflow replays ui_options into the parameter's stored dict on load, where
    # "simple_dropdown" shadows the trait's choices. Writing the key through ui_options keeps
    # the stored copy in sync (and notifies the UI); updating the trait alone leaves the
    # dropdown stuck at the save-time choices after a reload.
    parameter.update_ui_options_key("simple_dropdown", choices)

    current_value = node.get_parameter_value(parameter_name)
    if current_value not in choices:
        logger.warning(
            "%s: %r is not available with the current settings, so %s was reset to %r.",
            node.name,
            current_value,
            parameter_name,
            fallback,
        )
        node.set_parameter_value(parameter_name, fallback)
