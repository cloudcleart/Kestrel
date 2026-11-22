# Compatibility shim: moved to tiny_llm.harness.protocol.actions.
# Removed once every agent/ module has been migrated into harness/.

from ..harness.protocol.actions import (  # noqa: F401
    TOOL_FIELDS,
    AgentAction,
    AgentError,
    FinalAction,
    ToolAction,
    build_system_prompt,
    parse_action,
)
