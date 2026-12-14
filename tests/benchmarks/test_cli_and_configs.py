"""Unit tests for suite YAML configs, CLI parsing, mock adapters, and architecture isolation."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Sequence

import pytest

from benchmarks.adapters import normalize_engine_name
from benchmarks.adapters.base import (
    DecodeOutput,
    EngineMetadata,
    InferenceEngineAdapter,
    NativeGenerateResult,
    PrefillOutput,
)
from benchmarks.datasets import BenchmarkSample
from benchmarks.main import build_parser, load_suite_config
from benchmarks.metrics.memory import KvCacheStats, MemorySnapshot
from benchmarks.runners.inference import run_controlled_request
from benchmarks.runners.kv_cache import compute_page_boundaries


class MockAdapter(InferenceEngineAdapter):
    """In-memory mock engine adapter verifying runner logic without a GPU."""

    def __init__(self) -> None:
        self.reset_called = False
        self._meta = EngineMetadata(
            engine_id="kestrel-paged",
            display_name="Mock Kestrel",
            engine_family="kestrel",
            weight_format="W4",
            quantization_bits=4,
            quantization_group_size=128,
            attention_backend="mock",
            linear_backend="mock",
            kv_cache_type="mock_paged",
            custom_kernels=("paged_attention",),
        )

    @property
    def metadata(self) -> EngineMetadata:
        return self._meta

    @property
    def model_id(self) -> str:
        return "mock-qwen3"

    @property
    def model_revision(self) -> str | None:
        return "rev1"

    @property
    def model_load_time_ms(self) -> float | None:
        return 123.4

    @property
    def model_weight_bytes(self) -> int | None:
        return 400 * 1024 * 1024

    @property
    def vocab_size(self) -> int:
        return 1000

    @property
    def eos_token_ids(self) -> set[int]:
        return {999}

    @property
    def special_token_ids(self) -> set[int]:
        return {0, 999}

    @property
    def max_position_embeddings(self) -> int:
        return 4096

    @property
    def model_config(self) -> dict[str, Any]:
        return {"vocab_size": 1000}

    @property
    def tokenizer(self) -> Any:
        return None

    def load_model(self, model_id: str, *, device: str = "gpu", offline: bool = False) -> float:
        return 123.4

    def tokenize(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return [10, 20, 30]

    def detokenize(self, token_ids: Sequence[int]) -> str:
        return " ".join(str(t) for t in token_ids)

    def create_cache(self) -> Any:
        return {"offset": 0}

    def prefill(
        self,
        token_ids: Sequence[int],
        cache: Any,
        *,
        logits_to_keep: int | None = 1,
        return_logits: bool = False,
    ) -> PrefillOutput:
        cache["offset"] = len(token_ids)
        return PrefillOutput(token_id=42, forward_ns=5_000_000)

    def decode(
        self,
        token_id: int,
        offset: int,
        cache: Any,
        *,
        return_logits: bool = False,
    ) -> DecodeOutput:
        cache["offset"] = offset + 1
        return DecodeOutput(token_id=token_id + 1, forward_ns=1_000_000)

    def generate(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_new_tokens: int,
        ignore_eos: bool = True,
        cache: Any | None = None,
        detokenize_output: bool = True,
    ) -> NativeGenerateResult:
        raise NotImplementedError

    def reset_cache(self, cache: Any, *, reset_pools: bool = False) -> None:
        self.reset_called = True

    def get_memory_stats(self) -> MemorySnapshot:
        return MemorySnapshot(
            active_bytes=450 * 1024 * 1024,
            peak_bytes=500 * 1024 * 1024,
            cache_bytes=20 * 1024 * 1024,
            process_rss_bytes=700 * 1024 * 1024,
        )

    def get_kv_cache_stats(self, cache: Any) -> KvCacheStats:
        return KvCacheStats(
            cache_type="mock_paged",
            allocated_bytes=16 * 1024 * 1024,
            used_bytes=8 * 1024 * 1024,
            internal_fragmentation=0.5,
            memory_amplification=2.0,
        )

    def cleanup(self) -> None:
        pass


def test_suite_configs_load_cleanly():
    for name in ("quick", "standard", "full"):
        cfg = load_suite_config(name)
        assert cfg["suite"] == name
        assert cfg["seed"] == 42
        assert cfg["engines"]


def test_cli_parser_accepts_all_canonical_commands():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--suite",
            "quick",
            "--engine",
            "kestrel",
            "--engine",
            "mlx-lm",
            "--model",
            "qwen3-0.6b",
            "--input-len",
            "128,512",
            "--output-len",
            "128",
            "--warmup",
            "1",
            "--repeats",
            "3",
            "--offline",
            "--cooldown-seconds",
            "0.5",
        ]
    )
    assert args.suite == "quick"
    assert args.offline is True
    assert args.cooldown_seconds == 0.5
    assert normalize_engine_name("kestrel") == "kestrel-paged"
    assert normalize_engine_name("mlx") == "mlx-lm"


def test_page_boundary_generation():
    boundaries = compute_page_boundaries(128, max_context=2048)
    assert boundaries == [
        127, 128, 129,
        255, 256, 257,
        511, 512, 513,
        1023, 1024, 1025,
        2047, 2048, 2049,
    ]


def test_controlled_request_with_mock_adapter():
    adapter = MockAdapter()
    sample = BenchmarkSample(
        sample_id="mock_1",
        dataset="synthetic",
        prompt_token_ids=[1, 2, 3, 4],
        max_new_tokens=5,
    )
    record = run_controlled_request(adapter, sample, ignore_eos=True, detokenize=True)
    assert adapter.reset_called is True
    assert record["output_tokens"] == 5
    assert record["metrics"]["decode_tokens"] == 4
    assert len(record["trace"]["token_timestamps_ns"]) == 5
    assert record["memory"]["inference_delta_mb"] == pytest.approx(100.0)


def test_engine_layers_never_import_benchmarks():
    """Enforce downward dependency rule: src/tiny_llm must never depend on benchmarks."""
    src_root = Path(__file__).resolve().parents[2] / "src" / "tiny_llm"
    violations: list[str] = []
    for py_file in sorted(src_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "benchmarks" or alias.name.startswith("benchmarks."):
                        violations.append(f"{py_file}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "benchmarks" or mod.startswith("benchmarks."):
                    violations.append(f"{py_file}:{node.lineno} imports from {mod}")
    assert not violations, f"Reverse dependency detected: {violations}"
