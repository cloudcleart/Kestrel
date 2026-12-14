"""Deterministic synthetic token dataset generator and standard length matrix."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Any, Sequence

from .base import (
    BenchmarkSample,
    DatasetBundle,
    DatasetManifest,
    cache_key_for_config,
    compute_samples_sha256,
    default_dataset_cache_dir,
    load_cached_bundle,
    save_cached_bundle,
    utc_now_iso,
)


@dataclass(frozen=True)
class SyntheticCase:
    """One synthetic benchmark shape ``(input_tokens, output_tokens, batch_size)``."""

    input_tokens: int
    output_tokens: int
    batch_size: int = 1

    @property
    def sample_id(self) -> str:
        """Returns deterministic sample ID for this synthetic matrix case."""
        return f"synthetic_in{self.input_tokens}_out{self.output_tokens}_b{self.batch_size}"


STANDARD_SYNTHETIC_MATRIX: tuple[SyntheticCase, ...] = (
    SyntheticCase(128, 128, 1),
    SyntheticCase(256, 128, 1),
    SyntheticCase(512, 128, 1),
    SyntheticCase(1024, 128, 1),
    SyntheticCase(2048, 128, 1),
    SyntheticCase(4096, 128, 1),
    SyntheticCase(8192, 128, 1),
    SyntheticCase(16384, 128, 1),
    SyntheticCase(128, 512, 1),
    SyntheticCase(128, 1024, 1),
)


def generate_synthetic_tokens(
    length: int,
    *,
    vocab_size: int,
    seed: int = 42,
    excluded_token_ids: set[int] | None = None,
) -> list[int]:
    """
    Generates deterministic random token IDs suitable for ordinary prompt inputs.

    Excludes special tokens (EOS, BOS, PAD, added special tokens) and avoids
    low byte-level control IDs ``[0, 256)`` when ``vocab_size > 512``.

    Args:
        length: Number of token IDs to generate (must be > 0).
        vocab_size: Model vocabulary size (must be > 0).
        seed: Deterministic PRNG seed (default ``42``).
        excluded_token_ids: Special token IDs to exclude from sampling.

    Returns:
        Deterministic list of ``length`` integer token IDs.

    Raises:
        ValueError: If ``length <= 0``, ``vocab_size <= 0``, or no valid token IDs remain.
    """
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")

    excluded = set(excluded_token_ids or ())
    low = 256 if vocab_size > 512 else 0
    high = vocab_size - 1
    if low > high:
        low = 0

    # Verify at least one allowed token exists in [low, high].
    if all(tok in excluded for tok in range(low, min(low + len(excluded) + 1, high + 1))):
        allowed = [tok for tok in range(0, vocab_size) if tok not in excluded]
        if not allowed:
            raise ValueError("No valid non-special token IDs available in vocabulary")
        rng = Random(seed)
        return [rng.choice(allowed) for _ in range(length)]

    rng = Random(seed)
    tokens: list[int] = []
    for _ in range(length):
        tok = rng.randint(low, high)
        while tok in excluded:
            tok = rng.randint(low, high)
        tokens.append(tok)
    return tokens


def filter_feasible_cases(
    cases: Sequence[SyntheticCase],
    *,
    max_position_embeddings: int,
    physical_memory_bytes: int | None = None,
    model_config: dict[str, Any] | None = None,
    engine_id: str | None = None,
) -> tuple[list[SyntheticCase], list[dict[str, Any]]]:
    """
    Filters synthetic cases against model context limits and device memory budget.

    Args:
        cases: Candidate synthetic test cases.
        max_position_embeddings: Model's maximum supported sequence length.
        physical_memory_bytes: Host physical unified memory in bytes (optional).
        model_config: Model architecture config for estimating KV + attention footprint.
        engine_id: Optional engine identifier (e.g. ``"kestrel-reference"`` has O(L^2)
            full recompute cost and dequantized BF16 weights).

    Returns:
        Tuple of ``(feasible_cases, skipped_records)``.
    """
    feasible: list[SyntheticCase] = []
    skipped: list[dict[str, Any]] = []

    cfg = model_config or {}
    num_layers = int(cfg.get("num_hidden_layers", 28))
    num_kv_heads = int(cfg.get("num_key_value_heads", 8))
    head_dim = int(cfg.get("head_dim", 128))

    # Conservative working-set budget on Apple Silicon unified memory (65% of RAM).
    budget_bytes = (
        int(physical_memory_bytes * 0.65)
        if physical_memory_bytes is not None and physical_memory_bytes > 0
        else None
    )

    for case in cases:
        total_len = case.input_tokens + case.output_tokens
        if total_len > max_position_embeddings:
            skipped.append(
                {
                    "case": case.sample_id,
                    "reason": (
                        f"total_len={total_len} exceeds model "
                        f"max_position_embeddings={max_position_embeddings}"
                    ),
                }
            )
            continue

        # Reference model materializes O(H_q * L * L * 4) FP32 attention scores.
        if engine_id == "kestrel-reference" and case.input_tokens > 1024:
            skipped.append(
                {
                    "case": case.sample_id,
                    "reason": (
                        "kestrel-reference uses dense FP32 O(L^2) attention without "
                        "KV cache; skipped above 1024 input tokens"
                    ),
                }
            )
            continue

        if budget_bytes is not None:
            # Estimate KV cache bytes (BF16 = 2 bytes, K and V) + workspace headroom.
            kv_bytes = 2 * num_layers * num_kv_heads * total_len * head_dim * 2 * case.batch_size
            # Kestrel fused falls back to FP32 grouped SDPA for prefill (O(H_q * L^2 * 4)).
            num_heads = int(cfg.get("num_attention_heads", 16))
            extra_attn_bytes = 0
            if engine_id == "kestrel-fused" and case.input_tokens > 256:
                extra_attn_bytes = num_heads * case.input_tokens * case.input_tokens * 4
            estimated = kv_bytes + extra_attn_bytes
            if estimated > budget_bytes:
                skipped.append(
                    {
                        "case": case.sample_id,
                        "reason": (
                            f"estimated memory {estimated / (1024**3):.2f} GiB exceeds "
                            f"device safe budget {budget_bytes / (1024**3):.2f} GiB"
                        ),
                    }
                )
                continue

        feasible.append(case)
    return feasible, skipped


def build_synthetic_bundle(
    cases: Sequence[SyntheticCase] | None = None,
    *,
    vocab_size: int,
    seed: int = 42,
    excluded_token_ids: set[int] | None = None,
    tokenizer_id: str = "unknown",
    cache_dir: Path | None = None,
    use_cache: bool = True,
) -> DatasetBundle:
    """
    Constructs (or loads from local cache) a deterministic synthetic dataset bundle.

    Each test case receives an independent deterministic sub-seed derived from
    ``(seed, case.input_tokens, case.output_tokens, case.batch_size)`` so adding
    or removing cases never perturbs the token IDs of existing cases.

    Args:
        cases: Sequence of ``SyntheticCase`` entries; defaults to ``STANDARD_SYNTHETIC_MATRIX``.
        vocab_size: Model vocabulary size.
        seed: Base random seed (default ``42``).
        excluded_token_ids: Special token IDs to avoid.
        tokenizer_id: Model/tokenizer ID recorded in the manifest.
        cache_dir: Optional directory to save/load cached samples.
        use_cache: Whether to read/write the local cache.

    Returns:
        ``DatasetBundle`` with samples and verified provenance manifest.
    """
    selected_cases = list(cases) if cases is not None else list(STANDARD_SYNTHETIC_MATRIX)
    excluded_sorted = sorted(excluded_token_ids or ())
    prep_config = {
        "cases": [
            {
                "input_tokens": c.input_tokens,
                "output_tokens": c.output_tokens,
                "batch_size": c.batch_size,
            }
            for c in selected_cases
        ],
        "vocab_size": vocab_size,
        "seed": seed,
        "excluded_count": len(excluded_sorted),
        "tokenizer_id": tokenizer_id,
    }
    target_cache_dir = cache_dir or default_dataset_cache_dir()
    key = cache_key_for_config("synthetic", prep_config)

    if use_cache:
        cached = load_cached_bundle(target_cache_dir, key)
        if cached is not None:
            return cached

    samples: list[BenchmarkSample] = []
    for case in selected_cases:
        # Derive a stable per-case seed independent of list ordering.
        case_seed = (
            seed * 1_000_003
            + case.input_tokens * 9_176
            + case.output_tokens * 31
            + case.batch_size
        )
        token_ids = generate_synthetic_tokens(
            case.input_tokens,
            vocab_size=vocab_size,
            seed=case_seed,
            excluded_token_ids=set(excluded_sorted),
        )
        samples.append(
            BenchmarkSample(
                sample_id=case.sample_id,
                dataset="synthetic",
                prompt_token_ids=token_ids,
                max_new_tokens=case.output_tokens,
                batch_size=case.batch_size,
                metadata={"case_seed": case_seed},
            )
        )

    manifest = DatasetManifest(
        dataset_name="synthetic",
        dataset_source="synthetic",
        dataset_revision=None,
        seed=seed,
        num_samples=len(samples),
        tokenizer_id=tokenizer_id,
        chat_template_sha256=None,
        preprocessing_config=prep_config,
        sample_ids=[s.sample_id for s in samples],
        samples_sha256=compute_samples_sha256(samples),
        created_at_utc=utc_now_iso(),
    )
    bundle = DatasetBundle(manifest=manifest, samples=samples)
    if use_cache:
        save_cached_bundle(bundle, target_cache_dir, key)
    return bundle
