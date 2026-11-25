"""Internal loader for the compiled C++/Metal extension (``tiny_llm_ext``).

This module is the single boundary in ``tiny_llm`` that imports the native
extension built under ``src/extensions/``. Higher layers should call the
validated Python kernel wrappers in ``tiny_llm.kernels`` rather than importing
``tiny_llm_ext`` directly.
"""

import importlib
from typing import Any

tiny_llm_ext: Any | None

try:
    from extensions import tiny_llm_ext as _tiny_llm_ext
except ImportError:
    try:
        _tiny_llm_ext = importlib.import_module("tiny_llm_ext")
    except ImportError:
        # Allow pure-MLX wrappers to be imported before running `pdm run build-ext`.
        _tiny_llm_ext = None

tiny_llm_ext = _tiny_llm_ext

__all__ = ["tiny_llm_ext"]
