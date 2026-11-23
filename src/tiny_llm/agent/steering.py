# Compatibility shim: moved to tiny_llm.harness.session.steering.
# Removed once every agent/ module has been migrated into harness/.

from ..harness.session.steering import (  # noqa: F401
    AgentStatus,
    inspect_checkpoint,
    resume_with_steering,
)
