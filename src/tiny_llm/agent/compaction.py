# Compatibility shim: moved to tiny_llm.harness.context.compaction.
# Removed once every agent/ module has been migrated into harness/.

from ..harness.context.compaction import (  # noqa: F401
    CompactionResult,
    compact_completed_interactions,
)
