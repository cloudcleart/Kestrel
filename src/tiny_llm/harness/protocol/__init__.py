"""Harness protocol: the action and message contract between harness and model."""

from .actions import (
    TOOL_FIELDS,
    AgentAction,
    AgentError,
    FinalAction,
    ToolAction,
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
    "AgentAction",
    "AgentError",
    "FinalAction",
    "Generate",
    "Message",
    "ToolAction",
    "build_system_prompt",
    "initial_messages",
    "parse_action",
]
