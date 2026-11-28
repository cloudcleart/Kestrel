# Compatibility shim: moved to tiny_llm.serving.batch.
# Alias the module object so tests monkeypatching tiny_llm.batch._print_progress
# patch tiny_llm.serving.batch directly.

import sys

from .serving import batch as _serving_batch

sys.modules[__name__] = _serving_batch
