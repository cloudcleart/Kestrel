# Compatibility shim: moved to tiny_llm.harness.tools.evidence.
# Removed once every agent/ module has been migrated into harness/.

from ..harness.tools.evidence import (  # noqa: F401
    ArtifactRef,
    ArtifactStore,
    BoundedEvidenceWorkspace,
)
