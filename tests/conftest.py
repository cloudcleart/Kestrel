"""Shared configuration for running the project tests."""

import os
import sys
from pathlib import Path


def pytest_configure() -> None:
    """Use the project compiler wrapper for MLX CPU JIT kernels on macOS."""
    if sys.platform == "darwin":
        toolchain = Path(__file__).resolve().parents[1] / "scripts" / "toolchain"
        os.environ["PATH"] = f"{toolchain}{os.pathsep}{os.environ['PATH']}"
