# Compatibility shim: moved to tiny_llm.harness.tools.workspace.
# Removed once every agent/ module has been migrated into harness/.

from ..harness.tools.workspace import (  # noqa: F401
    ApprovalDecision,
    ToolPolicy,
    Workspace,
)
