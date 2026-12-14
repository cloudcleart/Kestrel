"""LongBench long-context dataset loader with subset balancing and caching."""

from __future__ import annotations

import json
from pathlib import Path
from random import Random
from typing import Any, Callable, Sequence

from .base import (
    BenchmarkSample,
    DatasetBundle,
    DatasetManifest,
    DatasetUnavailableError,
    assign_length_bucket,
    cache_key_for_config,
    chat_template_digest,
    compute_samples_sha256,
    default_dataset_cache_dir,
    format_chat_prompt,
    load_cached_bundle,
    save_cached_bundle,
    utc_now_iso,
)

LONGBENCH_DATASET_ID = "zai-org/LongBench"
LONGBENCH_SUBSETS: tuple[str, ...] = (
    "multifieldqa_zh",
    "multifieldqa_en",
    "dureader",
    "gov_report",
    "lcc",
    "repobench-p",
)

_TASK_PROMPT_TEMPLATES: dict[str, str] = {
    "multifieldqa_zh": "请根据以下材料简洁准确地回答问题。\n\n材料：\n{context}\n\n问题：{input}\n回答：",
    "multifieldqa_en": (
        "Read the following text and answer the question concisely.\n\n"
        "Passage:\n{context}\n\nQuestion: {input}\nAnswer:"
    ),
    "dureader": "请基于以下多篇文档回答问题。\n\n文档：\n{context}\n\n问题：{input}\n回答：",
    "gov_report": (
        "Summarize the following government report concisely.\n\n"
        "Report:\n{context}\n\nSummary:"
    ),
    "lcc": "Complete the following code snippet.\n\n{context}\n{input}",
    "repobench-p": (
        "Complete the next line of code given the repository context.\n\n"
        "{context}\n{input}"
    ),
}


def format_longbench_record(
    subset: str,
    record: dict[str, Any],
    tokenizer: Any,
) -> str:
    """
    Formats a raw LongBench example into a prompt using the task template and chat template.

    Args:
        subset: LongBench task name (e.g. ``"multifieldqa_en"``).
        record: Raw dataset record with ``"context"`` and ``"input"`` fields.
        tokenizer: Model tokenizer for chat template rendering.

    Returns:
        Formatted prompt string.
    """
    template = _TASK_PROMPT_TEMPLATES.get(subset, "{context}\n\n{input}")
    user_prompt = template.format(
        context=str(record.get("context", "")),
        input=str(record.get("input", "")),
    ).strip()
    return format_chat_prompt(tokenizer, [{"role": "user", "content": user_prompt}])


def prepare_longbench_samples(
    records_by_subset: dict[str, Sequence[dict[str, Any]]],
    *,
    tokenizer: Any,
    tokenize_fn: Callable[[str], list[int]],
    num_samples: int = 50,
    max_new_tokens: int = 128,
    max_input_tokens: int = 16384,
    seed: int = 42,
    tokenizer_id: str = "unknown",
    dataset_revision: str | None = None,
) -> DatasetBundle:
    """
    Tokenizes LongBench examples with the model tokenizer and balances across tasks/lengths.

    Uses actual tokenizer token counts (never character/string lengths) for filtering
    and length-bucket stratification.

    Args:
        records_by_subset: Mapping from subset name to raw records.
        tokenizer: Model tokenizer.
        tokenize_fn: Callable converting formatted prompt text to token IDs.
        num_samples: Total target samples across subsets (default ``50``).
        max_new_tokens: Max generated tokens per sample.
        max_input_tokens: Upper bound on tokenized prompt length.
        seed: Deterministic seed (default ``42``).
        tokenizer_id: Tokenizer identifier recorded in manifest.
        dataset_revision: Optional HF revision hash.

    Returns:
        ``DatasetBundle`` with balanced LongBench samples and manifest.
    """
    rng = Random(seed)
    subsets = [s for s in LONGBENCH_SUBSETS if s in records_by_subset]
    for extra in records_by_subset:
        if extra not in subsets:
            subsets.append(extra)

    per_subset_candidates: dict[str, list[BenchmarkSample]] = {}
    for subset in subsets:
        raw_list = list(enumerate(records_by_subset[subset]))
        rng.shuffle(raw_list)
        valid: list[BenchmarkSample] = []
        # Tokenize a generous pool per subset so we can stratify by actual token length.
        target_pool = max(num_samples, 30)
        for raw_idx, record in raw_list:
            if len(valid) >= target_pool:
                break
            prompt_text = format_longbench_record(subset, record, tokenizer)
            token_ids = [int(t) for t in tokenize_fn(prompt_text)]
            if not token_ids or len(token_ids) > max_input_tokens:
                continue
            raw_id = str(record.get("_id", raw_idx))
            valid.append(
                BenchmarkSample(
                    sample_id=f"longbench_{subset}_{raw_id}",
                    dataset="longbench",
                    prompt_token_ids=token_ids,
                    max_new_tokens=max_new_tokens,
                    batch_size=1,
                    bucket=assign_length_bucket(len(token_ids)),
                    task=subset,
                    prompt_text=prompt_text,
                    metadata={
                        "subset": subset,
                        "raw_index": raw_idx,
                        "token_length": len(token_ids),
                    },
                )
            )
        # Sort by tokenized length so evenly-spaced selection covers short/medium/long.
        valid.sort(key=lambda s: len(s.prompt_token_ids))
        per_subset_candidates[subset] = valid

    # Round-robin stratified selection across subsets to cover tasks & lengths evenly.
    selected: list[BenchmarkSample] = []
    if subsets:
        base_quota = max(1, num_samples // len(subsets))
        remainder = max(0, num_samples - base_quota * len(subsets))
        used_ids: set[str] = set()
        for idx, subset in enumerate(subsets):
            pool = per_subset_candidates.get(subset, [])
            quota = base_quota + (1 if idx < remainder else 0)
            if not pool:
                continue
            if len(pool) <= quota:
                picks = pool
            else:
                step = (len(pool) - 1) / max(1, quota - 1)
                picks = [pool[round(i * step)] for i in range(quota)]
            for sample in picks:
                if sample.sample_id not in used_ids and len(selected) < num_samples:
                    selected.append(sample)
                    used_ids.add(sample.sample_id)

        # Backfill if any subset had fewer candidates than its quota.
        if len(selected) < num_samples:
            for subset in subsets:
                for sample in per_subset_candidates.get(subset, []):
                    if sample.sample_id not in used_ids and len(selected) < num_samples:
                        selected.append(sample)
                        used_ids.add(sample.sample_id)

    prep_config = {
        "dataset_id": LONGBENCH_DATASET_ID,
        "dataset_revision": dataset_revision,
        "subsets": subsets,
        "num_samples": num_samples,
        "max_new_tokens": max_new_tokens,
        "max_input_tokens": max_input_tokens,
        "seed": seed,
        "tokenizer_id": tokenizer_id,
        "chat_template_sha256": chat_template_digest(tokenizer),
    }
    manifest = DatasetManifest(
        dataset_name="longbench",
        dataset_source=LONGBENCH_DATASET_ID,
        dataset_revision=dataset_revision,
        seed=seed,
        num_samples=len(selected),
        tokenizer_id=tokenizer_id,
        chat_template_sha256=chat_template_digest(tokenizer),
        preprocessing_config=prep_config,
        sample_ids=[s.sample_id for s in selected],
        samples_sha256=compute_samples_sha256(selected),
        created_at_utc=utc_now_iso(),
    )
    return DatasetBundle(manifest=manifest, samples=selected)


def load_longbench_dataset(
    *,
    tokenizer: Any,
    tokenize_fn: Callable[[str], list[int]],
    subsets: Sequence[str] = LONGBENCH_SUBSETS,
    num_samples: int = 50,
    max_new_tokens: int = 128,
    max_input_tokens: int = 16384,
    seed: int = 42,
    tokenizer_id: str = "unknown",
    dataset_revision: str | None = None,
    offline: bool = False,
    cache_dir: Path | None = None,
    local_dir: Path | None = None,
) -> DatasetBundle:
    """
    Loads LongBench subsets from local cache, local directory, or Hugging Face Hub.

    Args:
        tokenizer: Model tokenizer used for chat template rendering.
        tokenize_fn: Callable converting formatted prompt text to token IDs.
        subsets: LongBench task subsets to include.
        num_samples: Total target samples (default ``50``).
        max_new_tokens: Max generated tokens per sample.
        max_input_tokens: Maximum allowed prompt token length.
        seed: Deterministic seed (default ``42``).
        tokenizer_id: Model/tokenizer identifier for cache keying.
        dataset_revision: Optional HF dataset revision.
        offline: If True, disallow network fetches.
        cache_dir: Optional cache root directory.
        local_dir: Optional directory containing ``<subset>.jsonl`` files.

    Returns:
        Prepared ``DatasetBundle``.

    Raises:
        DatasetUnavailableError: If no LongBench subsets could be loaded.
    """
    subset_list = list(subsets)
    target_cache_dir = cache_dir or default_dataset_cache_dir()
    prep_config = {
        "dataset_id": LONGBENCH_DATASET_ID,
        "dataset_revision": dataset_revision,
        "subsets": subset_list,
        "num_samples": num_samples,
        "max_new_tokens": max_new_tokens,
        "max_input_tokens": max_input_tokens,
        "seed": seed,
        "tokenizer_id": tokenizer_id,
        "chat_template_sha256": chat_template_digest(tokenizer),
    }
    key = cache_key_for_config("longbench", prep_config)
    cached = load_cached_bundle(target_cache_dir, key)
    if cached is not None:
        return cached

    records_by_subset: dict[str, list[dict[str, Any]]] = {}
    errors: list[str] = []

    if local_dir is not None:
        for subset in subset_list:
            candidate = local_dir / f"{subset}.jsonl"
            if candidate.exists():
                records_by_subset[subset] = [
                    json.loads(line)
                    for line in candidate.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
    else:
        for subset in subset_list:
            try:
                import huggingface_hub

                data_path = huggingface_hub.hf_hub_download(
                    repo_id=LONGBENCH_DATASET_ID,
                    filename=f"data/{subset}.jsonl",
                    repo_type="dataset",
                    revision=dataset_revision,
                    local_files_only=offline,
                )
                records_by_subset[subset] = [
                    json.loads(line)
                    for line in Path(data_path).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                continue
            except Exception as exc_hub:
                try:
                    from datasets import DownloadConfig, load_dataset  # type: ignore[import-untyped]

                    ds = load_dataset(
                        LONGBENCH_DATASET_ID,
                        subset,
                        split="test",
                        revision=dataset_revision,
                        download_config=DownloadConfig(local_files_only=offline),
                    )
                    records_by_subset[subset] = [dict(row) for row in ds]
                except Exception as exc_ds:
                    errors.append(f"{subset}: {exc_hub} / {exc_ds}")

    if not records_by_subset:
        raise DatasetUnavailableError(
            f"LongBench dataset ({LONGBENCH_DATASET_ID}) unavailable "
            f"(offline={offline}): {'; '.join(errors)}"
        )

    bundle = prepare_longbench_samples(
        records_by_subset,
        tokenizer=tokenizer,
        tokenize_fn=tokenize_fn,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        max_input_tokens=max_input_tokens,
        seed=seed,
        tokenizer_id=tokenizer_id,
        dataset_revision=dataset_revision,
    )
    if not bundle.samples:
        raise DatasetUnavailableError("LongBench produced zero valid tokenized samples")
    save_cached_bundle(bundle, target_cache_dir, key)
    return bundle
