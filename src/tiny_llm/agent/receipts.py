# Compatibility shim: moved to tiny_llm.harness.tools.receipts.
# Removed once every agent/ module has been migrated into harness/.

from ..harness.tools.receipts import EffectReceipt, ReceiptStore  # noqa: F401
