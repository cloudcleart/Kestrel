"""Unit tests for Synthetic, ShareGPT, and LongBench datasets and caching (no GPU)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.datasets import (
    DatasetUnavailableError,
    STANDARD_SYNTHETIC_MATRIX,
    SyntheticCase,
    assign_length_bucket,
    build_synthetic_bundle,
    filter_feasible_cases,
    generate_synthetic_tokens,
    load_longbench_dataset,
    load_sharegpt_dataset,
)
from benchmarks.datasets.longbench import prepare_longbench_samples
from benchmarks.datasets.sharegpt import parse_sharegpt_conversation, prepare_sharegpt_samples


class MockTokenizer:
    """Whitespace-based deterministic mock tokenizer for GPU-free unit tests."""

    chat_template = "mock-chat-v1"

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True
    ):
        del tokenize
        lines = [f"<{m['role']}>{m['content']}" for m in messages]
        if add_generation_prompt:
            lines.append("<assistant>")
        return "\n".join(lines)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [1000 + (abs(hash(tok)) % 5000) for tok in text.split()]


def test_synthetic_determinism_and_special_token_exclusion(tmp_path: Path):
    excluded = {0, 1, 2, 151643, 151645}
    t1 = generate_synthetic_tokens(
        64, vocab_size=151936, seed=42, excluded_token_ids=excluded
    )
    t2 = generate_synthetic_tokens(
        64, vocab_size=151936, seed=42, excluded_token_ids=excluded
    )
    assert t1 == t2
    assert len(t1) == 64
    assert all(tok not in excluded and tok >= 256 for tok in t1)

    bundle1 = build_synthetic_bundle(
        [SyntheticCase(128, 128, 1), SyntheticCase(512, 128, 1)],
        vocab_size=151936,
        seed=42,
        excluded_token_ids=excluded,
        tokenizer_id="mock-qwen3",
        cache_dir=tmp_path,
        use_cache=True,
    )
    bundle2 = build_synthetic_bundle(
        [SyntheticCase(128, 128, 1), SyntheticCase(512, 128, 1)],
        vocab_size=151936,
        seed=42,
        excluded_token_ids=excluded,
        tokenizer_id="mock-qwen3",
        cache_dir=tmp_path,
        use_cache=True,
    )
    assert bundle1.manifest.samples_sha256 == bundle2.manifest.samples_sha256
    assert bundle1.samples[0].prompt_token_ids == bundle2.samples[0].prompt_token_ids


def test_standard_synthetic_matrix_and_feasibility_filter():
    assert len(STANDARD_SYNTHETIC_MATRIX) == 10
    feasible, skipped = filter_feasible_cases(
        STANDARD_SYNTHETIC_MATRIX,
        max_position_embeddings=4096,
        physical_memory_bytes=8 * 1024**3,
        model_config={"num_hidden_layers": 28, "num_key_value_heads": 8, "head_dim": 128},
    )
    assert all(c.input_tokens + c.output_tokens <= 4096 for c in feasible)
    assert any("4096" in item["reason"] for item in skipped)


def test_length_buckets():
    assert assign_length_bucket(128) == "0-256"
    assert assign_length_bucket(257) == "257-512"
    assert assign_length_bucket(1024) == "513-1024"
    assert assign_length_bucket(2048) == "1025-2048"
    assert assign_length_bucket(4096) == "2049-4096"
    assert assign_length_bucket(8192) == "4097-8192"
    assert assign_length_bucket(16384) == "8193+"


def test_sharegpt_parsing_bucketing_and_local_cache(tmp_path: Path):
    tok = MockTokenizer()
    records = [
        {
            "id": f"conv_{i}",
            "conversations": [
                {"from": "human", "value": "hello " * (10 + i * 5)},
                {"from": "gpt", "value": "hi there"},
                {"from": "human", "value": "follow up question"},
            ],
        }
        for i in range(12)
    ]
    parsed = parse_sharegpt_conversation(records[0])
    assert [m["role"] for m in parsed] == ["user", "assistant", "user"]

    bundle = prepare_sharegpt_samples(
        records,
        tokenizer=tok,
        tokenize_fn=tok.encode,
        num_samples=5,
        seed=42,
        tokenizer_id="mock",
    )
    assert len(bundle.samples) == 5
    assert bundle.manifest.seed == 42
    assert all(s.metadata["is_multi_turn"] for s in bundle.samples)
    assert all(s.prefix_token_ids is not None for s in bundle.samples)

    # Local JSON loading + disk caching round-trip
    local_json = tmp_path / "sharegpt.json"
    local_json.write_text(json.dumps(records), encoding="utf-8")
    loaded1 = load_sharegpt_dataset(
        tokenizer=tok,
        tokenize_fn=tok.encode,
        num_samples=5,
        seed=42,
        tokenizer_id="mock",
        cache_dir=tmp_path / "cache",
        local_json_path=local_json,
    )
    loaded2 = load_sharegpt_dataset(
        tokenizer=tok,
        tokenize_fn=tok.encode,
        num_samples=5,
        seed=42,
        tokenizer_id="mock",
        cache_dir=tmp_path / "cache",
        offline=True,
    )
    assert loaded1.manifest.samples_sha256 == loaded2.manifest.samples_sha256


def test_longbench_stratification_and_offline_error(tmp_path: Path):
    tok = MockTokenizer()
    records_by_subset = {
        subset: [
            {
                "_id": f"{subset}_{i}",
                "context": ("word " * (20 * (i + 1))).strip(),
                "input": "summarize",
            }
            for i in range(6)
        ]
        for subset in ("multifieldqa_zh", "multifieldqa_en", "lcc")
    }
    bundle = prepare_longbench_samples(
        records_by_subset,
        tokenizer=tok,
        tokenize_fn=tok.encode,
        num_samples=9,
        seed=42,
        tokenizer_id="mock",
    )
    assert len(bundle.samples) == 9
    tasks = {s.task for s in bundle.samples}
    assert tasks == {"multifieldqa_zh", "multifieldqa_en", "lcc"}

    # Offline with empty cache and missing local_dir raises DatasetUnavailableError cleanly
    with pytest.raises(DatasetUnavailableError):
        load_longbench_dataset(
            tokenizer=tok,
            tokenize_fn=tok.encode,
            subsets=("multifieldqa_en",),
            num_samples=2,
            seed=42,
            tokenizer_id="mock",
            offline=True,
            cache_dir=tmp_path / "empty_cache",
            local_dir=tmp_path / "missing_dir",
        )
