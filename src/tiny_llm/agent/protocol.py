# Compatibility shim: moved to tiny_llm.harness.core.protocol.
# Removed once every agent/ module has been migrated into harness/.

from ..harness.core.protocol import (  # noqa: F401
    TOOL_FIELDS,
    AgentAction,
    AgentError,
    FinalAction,
    ToolAction,
    build_system_prompt,
    parse_action,
)
