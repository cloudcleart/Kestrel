# Compatibility shim: split into tiny_llm.harness.core.types and
# tiny_llm.harness.model_client.
# Removed once every agent/ module has been migrated into harness/.

from ..harness.core.types import (  # noqa: F401
    Generate,
    Message,
    initial_messages,
)
from ..harness.model_client import generate_response  # noqa: F401
