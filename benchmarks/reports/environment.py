"""Environment, hardware, git, and software dependency metadata collector."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any


def _run_text(command: list[str], cwd: Path | None = None) -> str | None:
    """Runs a subprocess command and returns trimmed stdout, or None on error."""
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if completed.returncode != 0:
            return None
        return completed.stdout.strip()
    except Exception:
        return None


def _pkg_version(name: str) -> str | None:
    """Returns installed package version or None if unavailable."""
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def _collect_macos_hardware() -> dict[str, Any]:
    """Collects Apple Silicon CPU/GPU/memory specs on macOS."""
    hardware: dict[str, Any] = {}
    if sys.platform != "darwin":
        return hardware

    raw = _run_text(
        ["system_profiler", "SPHardwareDataType", "SPDisplaysDataType", "-json"]
    )
    if raw:
        try:
            profile = json.loads(raw)
            hw = profile.get("SPHardwareDataType", [{}])[0]
            disp = profile.get("SPDisplaysDataType", [{}])[0]
            hardware["machine_name"] = hw.get("machine_name")
            hardware["machine_model"] = hw.get("machine_model")
            hardware["cpu_model"] = hw.get("chip_type") or hw.get("cpu_type")
            hardware["cpu_cores"] = hw.get("number_processors")
            hardware["gpu_model"] = disp.get("sppci_model")
            hardware["gpu_core_count"] = disp.get("sppci_cores")
            hardware["physical_memory_str"] = hw.get("physical_memory")
        except Exception:
            pass

    memsize_str = _run_text(["sysctl", "-n", "hw.memsize"])
    if memsize_str and memsize_str.isdigit():
        mem_bytes = int(memsize_str)
        hardware["physical_memory_bytes"] = mem_bytes
        hardware["physical_memory_gb"] = round(mem_bytes / (1024**3), 2)

    cpu_brand = _run_text(["sysctl", "-n", "machdep.cpu.brand_string"])
    if cpu_brand and not hardware.get("cpu_model"):
        hardware["cpu_model"] = cpu_brand

    sw_ver = _run_text(["sw_vers", "-productVersion"])
    sw_build = _run_text(["sw_vers", "-buildVersion"])
    if sw_ver:
        hardware["macos_version"] = f"{sw_ver} ({sw_build})" if sw_build else sw_ver

    return hardware


def collect_environment_metadata(
    *,
    repo_root: Path | None = None,
    model_info: dict[str, Any] | None = None,
    datasets_info: dict[str, Any] | None = None,
    benchmark_config: dict[str, Any] | None = None,
    include_mlx_device: bool = True,
) -> dict[str, Any]:
    """
    Collects full host, git, software, model, and dataset provenance metadata.

    Avoids importing MLX when ``include_mlx_device=False`` or when Metal is
    unavailable so unit tests run cleanly without a GPU.

    Args:
        repo_root: Repository root path for git commit & dirty checks.
        model_info: Optional loaded model ID, revision, and quantization config.
        datasets_info: Optional mapping of dataset names to manifest/revision dicts.
        benchmark_config: Optional benchmark run configuration dictionary.
        include_mlx_device: Whether to query ``mx.device_info()`` when available.

    Returns:
        JSON-serializable environment metadata dictionary.
    """
    root = repo_root or Path(__file__).resolve().parents[2]
    git_commit = _run_text(["git", "rev-parse", "HEAD"], cwd=root)
    git_branch = _run_text(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root)
    git_status = _run_text(["git", "status", "--porcelain"], cwd=root)

    hardware = _collect_macos_hardware()
    mlx_device: dict[str, Any] | None = None
    if include_mlx_device:
        try:
            import mlx.core as mx

            raw_info = mx.device_info()
            mlx_device = json.loads(json.dumps(raw_info, default=str))
            if not hardware.get("gpu_model") and mlx_device.get("device_name"):
                hardware["gpu_model"] = mlx_device["device_name"]
            if not hardware.get("physical_memory_bytes") and mlx_device.get("memory_size"):
                mem_bytes = int(mlx_device["memory_size"])
                hardware["physical_memory_bytes"] = mem_bytes
                hardware["physical_memory_gb"] = round(mem_bytes / (1024**3), 2)
        except Exception:
            mlx_device = None

    model_cfg = (model_info or {}).get("model_config", {})
    quantization = {
        "bits": model_cfg.get("quantization_bits"),
        "group_size": model_cfg.get("quantization_group_size"),
        "mode": "affine" if model_cfg.get("quantization_bits") else None,
    }

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": {
            "commit_sha": git_commit,
            "branch": git_branch,
            "working_tree_dirty": bool(git_status),
            "dirty_files_count": len(git_status.splitlines()) if git_status else 0,
        },
        "host": {
            "platform": platform.platform(),
            "os": platform.system(),
            "macos_version": hardware.get("macos_version") or platform.mac_ver()[0] or None,
            "machine": platform.machine(),
            "cpu_model": hardware.get("cpu_model") or platform.processor(),
            "cpu_cores": hardware.get("cpu_cores"),
            "gpu_model": hardware.get("gpu_model"),
            "gpu_core_count": hardware.get("gpu_core_count"),
            "physical_memory": hardware.get("physical_memory_str"),
            "physical_memory_bytes": hardware.get("physical_memory_bytes"),
            "physical_memory_gb": hardware.get("physical_memory_gb"),
            "mlx_device": mlx_device,
        },
        "software": {
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "mlx_version": _pkg_version("mlx"),
            "mlx_lm_version": _pkg_version("mlx-lm"),
            "numpy_version": _pkg_version("numpy"),
        },
        "model": {
            "model_id": (model_info or {}).get("model_id"),
            "revision": (model_info or {}).get("model_revision"),
            "quantization": quantization,
            "config": model_cfg,
        },
        "datasets": datasets_info or {},
        "benchmark_config": benchmark_config or {},
    }
