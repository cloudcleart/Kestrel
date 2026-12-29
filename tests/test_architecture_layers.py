"""Check five-layer dependency boundaries in Python and the Rust workspace."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import subprocess

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "tiny_llm"

LAYER_RANK: dict[str, int] = {
    "kernels": 0,
    "models": 1,
    "runtime": 2,
    "serving": 3,
    "harness": 4,
    "cli": 5,
}

# Allowed intra-harness subpackage dependencies (imports point strictly downward).
HARNESS_ALLOWED_SUBPACKAGES: dict[str, frozenset[str]] = {
    "protocol": frozenset({"protocol"}),
    "tools": frozenset({"protocol", "tools"}),
    "session": frozenset({"protocol", "session"}),
    "context": frozenset({"protocol", "tools", "context"}),
    "eval": frozenset({"protocol", "tools", "session", "eval"}),
}

LEGACY_SHIM_MODULES: frozenset[str] = frozenset(
    {
        "agent",
        "attention",
        "basics",
        "batch",
        "embedding",
        "generate",
        "kv_cache",
        "layer_norm",
        "moe",
        "paged_kv_cache",
        "positional_encoding",
        "quantize",
        "qwen3_week1",
        "qwen3_week2",
        "qwen3_week3",
        "sampler",
        "week2_kernels",
    }
)


def _module_parts(path: Path) -> tuple[str, ...]:
    """
    Converts a Python source path under src/tiny_llm into dotted module parts.

    Args:
        path: Absolute path to a .py file inside PACKAGE_ROOT.

    Returns:
        Tuple of module segments starting with "tiny_llm".
    """
    rel = path.relative_to(PACKAGE_ROOT).with_suffix("")
    parts = rel.parts
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ("tiny_llm", *parts)


def _resolve_import_from(
    current_parts: tuple[str, ...],
    is_package_init: bool,
    node: ast.ImportFrom,
) -> list[str]:
    """
    Resolves an ast.ImportFrom node to fully-qualified target module names.

    Args:
        current_parts: Dotted module parts of the importing file.
        is_package_init: Whether the importing file is an __init__.py module.
        node: Parsed ImportFrom AST node.

    Returns:
        List of resolved dotted module names referenced by the statement.
    """
    if node.level == 0:
        base = node.module or ""
        return [base] if base else []

    pkg_parts = current_parts if is_package_init else current_parts[:-1]
    up = node.level - 1
    if up > len(pkg_parts):
        return []
    anchor = pkg_parts[: len(pkg_parts) - up] if up else pkg_parts
    if node.module:
        return [".".join((*anchor, node.module))]
    return [".".join((*anchor, alias.name)) for alias in node.names]


def _is_type_checking_guard(node: ast.If) -> bool:
    """
    Returns True if an ast.If statement guards a TYPE_CHECKING-only block.

    Args:
        node: Parsed If AST node.

    Returns:
        True when the test expression is TYPE_CHECKING or typing.TYPE_CHECKING.
    """
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
    ):
        return True
    return False


def _collect_imports(
    path: Path, *, include_nested: bool = False
) -> list[tuple[int, str]]:
    """
    Extracts imported dotted module names from a source file via AST inspection.

    Args:
        path: Path to the Python source file to inspect.
        include_nested: When False, only top-level runtime statements (excluding
            ``if TYPE_CHECKING:`` blocks) are inspected. When True, all statements
            including function bodies are walked.

    Returns:
        List of (line_number, dotted_module_name) tuples.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    current_parts = _module_parts(path)
    is_pkg = path.name == "__init__.py"
    found: list[tuple[int, str]] = []

    def record(node: ast.stmt) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            for target in _resolve_import_from(current_parts, is_pkg, node):
                found.append((node.lineno, target))

    def walk_body(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                if _is_type_checking_guard(stmt):
                    continue
                walk_body(stmt.body)
                walk_body(stmt.orelse)
            elif isinstance(stmt, (ast.Try, ast.With, ast.For, ast.While)):
                walk_body(stmt.body)
                walk_body(getattr(stmt, "orelse", []))
                walk_body(getattr(stmt, "finalbody", []))
                for handler in getattr(stmt, "handlers", []):
                    walk_body(handler.body)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if include_nested:
                    walk_body(stmt.body)
            else:
                record(stmt)

    walk_body(tree.body)
    return found


def _iter_layer_files() -> list[tuple[str, Path]]:
    """
    Enumerates all Python source files belonging to the five architecture layers.

    Returns:
        Sorted list of (layer_name, file_path) tuples.
    """
    files: list[tuple[str, Path]] = []
    for layer in LAYER_RANK:
        layer_dir = PACKAGE_ROOT / layer
        assert layer_dir.is_dir(), f"missing layer directory: {layer_dir}"
        for path in sorted(layer_dir.rglob("*.py")):
            files.append((layer, path))
    return files


def test_five_layer_top_level_imports_are_strictly_downward():
    """Verify top-level imports never point upward or back into legacy shims."""
    violations: list[str] = []
    for layer, path in _iter_layer_files():
        rel = path.relative_to(PACKAGE_ROOT)
        for lineno, target in _collect_imports(path, include_nested=False):
            if target == "model_names" or target.startswith("model_names."):
                violations.append(
                    f"{rel}:{lineno} imports root compatibility module '{target}'"
                )
                continue
            if not target.startswith("tiny_llm."):
                continue
            parts = target.split(".")
            target_top = parts[1]
            if target_top in LEGACY_SHIM_MODULES:
                violations.append(
                    f"{rel}:{lineno} imports legacy shim 'tiny_llm.{target_top}'"
                )
            elif target_top in LAYER_RANK:
                if LAYER_RANK[target_top] > LAYER_RANK[layer]:
                    violations.append(
                        f"{rel}:{lineno} ({layer}) imports higher layer '{target}'"
                    )
    assert not violations, "Layer violations found:\n" + "\n".join(violations)


@pytest.mark.skipif(
    shutil.which("cargo") is None, reason="Rust toolchain not installed"
)
def test_rust_workspace_layer_dependencies():
    """Check local Cargo dependencies without building or downloading crates."""
    root = PACKAGE_ROOT.parents[1]
    metadata = json.loads(
        subprocess.check_output(
            [
                "cargo",
                "metadata",
                "--format-version=1",
                "--no-deps",
                "--locked",
                "--offline",
            ],
            cwd=root,
        )
    )
    layers = {}
    binaries = {}
    for package in metadata["packages"]:
        path = Path(package["manifest_path"]).relative_to(root / "rust")
        layer = path.parts[0]
        assert layer in LAYER_RANK, f"Unknown Rust layer in {path}"
        layers[package["name"]] = layer
        for target in package["targets"]:
            if "bin" in target["kind"]:
                assert layer == "cli", f"Binary outside rust/cli: {target['src_path']}"
                binaries[target["name"]] = Path(target["src_path"]).relative_to(root / "rust")

    assert binaries["kestrel-agent"] == Path("cli/agent.rs")
    assert binaries["kestrel-gateway"] == Path("cli/serve.rs")

    for package in metadata["packages"]:
        name = package["name"]
        for dep in package["dependencies"]:
            if dep["kind"] == "dev":
                continue
            if dep["name"] == "clap":
                assert layers[name] == "cli", f"{name} depends on CLI parsing"
            if dep["name"] not in layers:
                continue
            target = dep["name"]
            assert LAYER_RANK[layers[target]] <= LAYER_RANK[layers[name]], (
                f"{name} ({layers[name]}) depends on {target} ({layers[target]})"
            )
            if layers[name] == "harness" and layers[target] == "serving":
                assert target == "kestrel-proto", (
                    f"{name} imports server code: {target}"
                )
            if name == "kestrel-proto":
                pytest.fail(f"Wire protocol depends on implementation crate {target}")


def test_harness_internal_subpackage_layering():
    """Verify intra-harness subpackage imports follow protocol <- tools/session <- context/eval."""
    violations: list[str] = []
    harness_root = PACKAGE_ROOT / "harness"
    for path in sorted(harness_root.rglob("*.py")):
        rel = path.relative_to(harness_root)
        if len(rel.parts) < 2:
            # Top-level harness modules (__init__, branching, model_client) sit above subpackages.
            continue
        subpkg = rel.parts[0]
        allowed = HARNESS_ALLOWED_SUBPACKAGES.get(subpkg)
        if allowed is None:
            continue
        for lineno, target in _collect_imports(path, include_nested=False):
            if not target.startswith("tiny_llm.harness."):
                continue
            parts = target.split(".")
            target_sub = parts[2]
            if target_sub not in allowed:
                violations.append(
                    f"harness/{rel}:{lineno} ({subpkg}) imports disallowed harness module '{target}'"
                )
    assert not violations, "Harness internal violations:\n" + "\n".join(violations)


def test_native_extension_is_confined_to_kernels_ext():
    """Verify only kernels/_ext.py imports extensions/tiny_llm_ext and only kernels imports _ext."""
    ext_violations: list[str] = []
    private_ext_violations: list[str] = []

    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        rel = path.relative_to(PACKAGE_ROOT)
        rel_posix = rel.as_posix()
        for lineno, target in _collect_imports(path, include_nested=True):
            if (
                target == "extensions"
                or target.startswith("extensions.")
                or target == "tiny_llm_ext"
                or target.startswith("tiny_llm_ext.")
            ):
                if rel_posix != "kernels/_ext.py":
                    ext_violations.append(
                        f"{rel_posix}:{lineno} imports native extension '{target}' directly"
                    )
            if target == "tiny_llm.kernels._ext" and not rel_posix.startswith(
                "kernels/"
            ):
                private_ext_violations.append(
                    f"{rel_posix}:{lineno} imports private loader '{target}'"
                )

    assert not ext_violations, (
        "Direct native extension imports outside kernels/_ext.py:\n"
        + "\n".join(ext_violations)
    )
    assert not private_ext_violations, (
        "Private kernels._ext imports outside kernels/:\n"
        + "\n".join(private_ext_violations)
    )
