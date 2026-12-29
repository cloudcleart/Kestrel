"""Lazy loading for the optional Rust scheduling and page backends."""

from importlib import import_module, util
from pathlib import Path


def load_core():
    """Load the optional installed extension or this checkout's release build."""
    try:
        core = import_module("kestrel_core")
    except ModuleNotFoundError as exc:
        if exc.name != "kestrel_core":
            raise
        path = Path(__file__).resolve().parents[3] / "target/release/kestrel_core.so"
        if not path.is_file():
            raise ImportError(
                "Rust backends require kestrel_core. Build kestrel-core with "
                "--features python and install it or copy the extension to "
                "target/release/kestrel_core.so."
            ) from exc
        spec = util.spec_from_file_location("kestrel_core", path)
        core = util.module_from_spec(spec)
        spec.loader.exec_module(core)
    return core
