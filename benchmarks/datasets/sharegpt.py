"""ShareGPT conversation dataset loader with token bucketing and caching."""

from __future__ import annotations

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

SHAREGPT_DATASET_ID = "anon8231489123/ShareGPT_Vicuna_unfiltered"

_ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
}


def parse_sharegpt_conversation(record: dict[str, Any]) -> list[dict[str, str]]:
    """
    Normalizes one raw ShareGPT record into standard chat messages.

    Keeps all non-empty turns up to the last user turn so the formatted prompt
    ends on a user query ready for assistant generation.

    Args:
        record: Raw dataset record with a ``"conversations"`` list.

    Returns:
        Normalized list of ``{"role": ..., "content": ...}`` dicts, or ``[]``
        if the conversation has no valid user prompt.
    """
    raw_turns = record.get("conversations") or record.get("messages") or []
    messages: list[dict[str, str]] = []
    for turn in raw_turns:
        if not isinstance(turn, dict):
            continue
        raw_role = str(turn.get("from", turn.get("role", ""))).strip().lower()
        role = _ROLE_MAP.get(raw_role)
        content = str(turn.get("value", turn.get("content", ""))).strip()
        if role is None or not content:
            continue
        messages.append({"role": role, "content": content})

    # Trim trailing assistant turns so the benchmark asks the model to respond to a user turn.
    while messages and messages[-1]["role"] != "user":
        messages.pop()

    if not messages or not any(m["role"] == "user" for m in messages):
        return []
    return messages


def prepare_sharegpt_samples(
    records: Sequence[dict[str, Any]],
    *,
    tokenizer: Any,
    tokenize_fn: Callable[[str], list[int]],
    num_samples: int = 100,
    max_new_tokens: int = 128,
    max_input_tokens: int = 8192,
    seed: int = 42,
    tokenizer_id: str = "unknown",
    dataset_revision: str | None = None,
) -> DatasetBundle:
    """
    Filters, deterministically samples, and tokenizes ShareGPT conversations.

    Args:
        records: Raw ShareGPT records.
        tokenizer: Model tokenizer (for chat template formatting).
        tokenize_fn: Callable converting prompt text into token IDs.
        num_samples: Target number of valid conversations (default ``100``).
        max_new_tokens: Generation length cap per sample.
        max_input_tokens: Maximum allowed prompt token length.
        seed: Deterministic sampling seed (default ``42``).
        tokenizer_id: Model/tokenizer identifier for manifest tracking.
        dataset_revision: Optional HF dataset revision SHA.

    Returns:
        ``DatasetBundle`` containing sampled conversations and provenance manifest.
    """
    indexed = list(enumerate(records))
    rng = Random(seed)
    rng.shuffle(indexed)

    samples: list[BenchmarkSample] = []
    for raw_idx, record in indexed:
        if len(samples) >= num_samples:
            break
        messages = parse_sharegpt_conversation(record)
        if not messages:
            continue
        prompt_text = format_chat_prompt(tokenizer, messages)
        token_ids = [int(t) for t in tokenize_fn(prompt_text)]
        if not token_ids or len(token_ids) > max_input_tokens:
            continue

        # Capture prefix tokens from the first user turn when multi-turn.
        prefix_tokens: list[int] | None = None
        if len(messages) >= 3:
            prefix_text = format_chat_prompt(tokenizer, messages[:1])
            prefix_tokens = [int(t) for t in tokenize_fn(prefix_text)]

        raw_id = str(record.get("id", raw_idx))
        sample_id = f"sharegpt_{raw_id}"
        samples.append(
            BenchmarkSample(
                sample_id=sample_id,
                dataset="sharegpt",
                prompt_token_ids=token_ids,
                max_new_tokens=max_new_tokens,
                batch_size=1,
                bucket=assign_length_bucket(len(token_ids)),
                task="conversation",
                prompt_text=prompt_text,
                turns=messages,
                prefix_token_ids=prefix_tokens,
                metadata={
                    "raw_index": raw_idx,
                    "num_turns": len(messages),
                    "is_multi_turn": len(messages) >= 3,
                },
            )
        )

    prep_config = {
        "dataset_id": SHAREGPT_DATASET_ID,
        "dataset_revision": dataset_revision,
        "num_samples": num_samples,
        "max_new_tokens": max_new_tokens,
        "max_input_tokens": max_input_tokens,
        "seed": seed,
        "tokenizer_id": tokenizer_id,
        "chat_template_sha256": chat_template_digest(tokenizer),
    }
    manifest = DatasetManifest(
        dataset_name="sharegpt",
        dataset_source=SHAREGPT_DATASET_ID,
        dataset_revision=dataset_revision,
        seed=seed,
        num_samples=len(samples),
        tokenizer_id=tokenizer_id,
        chat_template_sha256=chat_template_digest(tokenizer),
        preprocessing_config=prep_config,
        sample_ids=[s.sample_id for s in samples],
        samples_sha256=compute_samples_sha256(samples),
        created_at_utc=utc_now_iso(),
    )
    return DatasetBundle(manifest=manifest, samples=samples)


def load_sharegpt_dataset(
    *,
    tokenizer: Any,
    tokenize_fn: Callable[[str], list[int]],
    num_samples: int = 100,
    max_new_tokens: int = 128,
    max_input_tokens: int = 8192,
    seed: int = 42,
    tokenizer_id: str = "unknown",
    dataset_revision: str | None = None,
    offline: bool = False,
    cache_dir: Path | None = None,
    local_json_path: Path | None = None,
) -> DatasetBundle:
    """
    Loads the cached or remote ShareGPT dataset in a reproducible, offline-safe manner.

    Args:
        tokenizer: Model tokenizer used for chat template rendering.
        tokenize_fn: Callable converting formatted prompt text to token IDs.
        num_samples: Number of valid conversations to sample (default ``100``).
        max_new_tokens: Default generation limit per conversation.
        max_input_tokens: Maximum prompt length in tokens.
        seed: Fixed random seed (default ``42``).
        tokenizer_id: Tokenizer identifier recorded in cache key & manifest.
        dataset_revision: Optional Hugging Face dataset revision.
        offline: If True, disallow network downloads.
        cache_dir: Optional cache root directory.
        local_json_path: Optional path to a local ShareGPT JSON/JSONL file.

    Returns:
        Prepared ``DatasetBundle``.

    Raises:
        DatasetUnavailableError: If ShareGPT is not cached and cannot be fetched.
    """
    import json

    target_cache_dir = cache_dir or default_dataset_cache_dir()
    prep_config = {
        "dataset_id": SHAREGPT_DATASET_ID,
        "dataset_revision": dataset_revision,
        "num_samples": num_samples,
        "max_new_tokens": max_new_tokens,
        "max_input_tokens": max_input_tokens,
        "seed": seed,
        "tokenizer_id": tokenizer_id,
        "chat_template_sha256": chat_template_digest(tokenizer),
    }
    key = cache_key_for_config("sharegpt", prep_config)
    cached = load_cached_bundle(target_cache_dir, key)
    if cached is not None:
        return cached

    records: list[dict[str, Any]]
    resolved_revision = dataset_revision
    if local_json_path is not None:
        if not local_json_path.exists():
            raise DatasetUnavailableError(
                f"Local ShareGPT file not found: {local_json_path}"
            )
        text = local_json_path.read_text(encoding="utf-8").strip()
        if text.startswith("["):
            records = json.loads(text)
        else:
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        try:
            import huggingface_hub

            data_file = huggingface_hub.hf_hub_download(
                repo_id=SHAREGPT_DATASET_ID,
                filename="ShareGPT_V3_unfiltered_cleaned_split.json",
                repo_type="dataset",
                revision=dataset_revision,
                local_files_only=offline,
            )
            records = json.loads(Path(data_file).read_text(encoding="utf-8"))
        except Exception as exc:
            try:
                from datasets import DownloadConfig, load_dataset  # type: ignore[import-untyped]

                ds = load_dataset(
                    SHAREGPT_DATASET_ID,
                    split="train",
                    revision=dataset_revision,
                    download_config=DownloadConfig(local_files_only=offline),
                )
                records = [dict(row) for row in ds]
            except Exception as exc2:
                raise DatasetUnavailableError(
                    f"ShareGPT dataset ({SHAREGPT_DATASET_ID}) unavailable "
                    f"(offline={offline}): {exc}; fallback error: {exc2}"
                ) from exc2

    bundle = prepare_sharegpt_samples(
        records,
        tokenizer=tokenizer,
        tokenize_fn=tokenize_fn,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        max_input_tokens=max_input_tokens,
        seed=seed,
        tokenizer_id=tokenizer_id,
        dataset_revision=resolved_revision,
    )
    if not bundle.samples:
        raise DatasetUnavailableError("ShareGPT produced zero valid tokenized samples")
    save_cached_bundle(bundle, target_cache_dir, key)
    return bundle
