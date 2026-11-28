"""Harness protocol: the action and message contract between harness and model."""

from .actions import (
    TOOL_FIELDS,
    TOOL_SPECS,
    AgentAction,
    AgentError,
    FinalAction,
    ToolAction,
    ToolHost,
    ToolPolicyView,
    ToolSpec,
    build_system_prompt,
    parse_action,
)
from .messages import (
    Generate,
    Message,
    initial_messages,
)

__all__ = [
    "TOOL_FIELDS",
    "TOOL_SPECS",
    "AgentAction",
    "AgentError",
    "FinalAction",
    "Generate",
    "Message",
    "ToolAction",
    "ToolHost",
    "ToolPolicyView",
    "ToolSpec",
    "build_system_prompt",
    "initial_messages",
    "parse_action",
]
