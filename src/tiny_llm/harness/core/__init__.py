"""Harness core: the action protocol shared by every harness subpackage."""

from .protocol import (
    TOOL_FIELDS,
    AgentAction,
    AgentError,
    FinalAction,
    ToolAction,
    build_system_prompt,
    parse_action,
)

__all__ = [
    "TOOL_FIELDS",
    "AgentAction",
    "AgentError",
    "FinalAction",
    "ToolAction",
    "build_system_prompt",
    "parse_action",
]
