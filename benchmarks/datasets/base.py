"""Shared dataset models, chat formatting, bucketing, and local caching."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence


class DatasetUnavailableError(RuntimeError):
    """Raised when an external dataset cannot be loaded from cache or network."""


TOKEN_LENGTH_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("0-256", 0, 256),
    ("257-512", 257, 512),
    ("513-1024", 513, 1024),
    ("1025-2048", 1025, 2048),
    ("2049-4096", 2049, 4096),
    ("4097-8192", 4097, 8192),
    ("8193+", 8193, None),
)


def assign_length_bucket(token_count: int) -> str:
    """
    Maps a token count to its standardized benchmark length bucket.

    Args:
        token_count: Non-negative prompt token count.

    Returns:
        Bucket label such as ``"0-256"`` or ``"4097-8192"``.
    """
    for label, low, high in TOKEN_LENGTH_BUCKETS:
        if token_count >= low and (high is None or token_count <= high):
            return label
    return "0-256"


def default_dataset_cache_dir() -> Path:
    """
    Returns the default local directory for cached preprocessed datasets.

    Respects ``KESTREL_BENCHMARK_CACHE_DIR`` if set; otherwise stores datasets
    outside the Git repository under ``~/.cache/kestrel_benchmarks/datasets``.

    Returns:
        Resolved ``Path`` to the dataset cache root.
    """
    env_override = os.environ.get("KESTREL_BENCHMARK_CACHE_DIR")
    if env_override:
        return Path(env_override).expanduser().resolve() / "datasets"
    return Path.home() / ".cache" / "kestrel_benchmarks" / "datasets"


@dataclass(frozen=True)
class BenchmarkSample:
    """
    One tokenized benchmark request shared identically across all engines.

    Attributes:
        sample_id: Stable deterministic sample identifier.
        dataset: Source dataset name (``"synthetic"``, ``"sharegpt"``, ``"longbench"``).
        prompt_token_ids: Pre-tokenized prompt token IDs.
        max_new_tokens: Maximum number of tokens to generate.
        batch_size: Request batch size (default 1).
        bucket: Token-length bucket label.
        task: Optional task/subset name (e.g. ``"multifieldqa_en"``).
        prompt_text: Optional formatted prompt string.
        turns: Optional list of conversation turns for multi-turn evaluation.
        prefix_token_ids: Optional shared prefix token IDs for prefix-cache tests.
        metadata: Additional sample-specific metadata.
    """

    sample_id: str
    dataset: str
    prompt_token_ids: list[int]
    max_new_tokens: int
    batch_size: int = 1
    bucket: str = ""
    task: str | None = None
    prompt_text: str | None = None
    turns: list[dict[str, str]] | None = None
    prefix_token_ids: list[int] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.bucket:
            object.__setattr__(
                self, "bucket", assign_length_bucket(len(self.prompt_token_ids))
            )

    def to_dict(self) -> dict[str, Any]:
        """Serializes the sample to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BenchmarkSample":
        """Reconstructs a ``BenchmarkSample`` from a JSON dictionary."""
        return cls(
            sample_id=str(payload["sample_id"]),
            dataset=str(payload["dataset"]),
            prompt_token_ids=[int(t) for t in payload["prompt_token_ids"]],
            max_new_tokens=int(payload["max_new_tokens"]),
            batch_size=int(payload.get("batch_size", 1)),
            bucket=str(payload.get("bucket", "")),
            task=payload.get("task"),
            prompt_text=payload.get("prompt_text"),
            turns=payload.get("turns"),
            prefix_token_ids=(
                None
                if payload.get("prefix_token_ids") is None
                else [int(t) for t in payload["prefix_token_ids"]]
            ),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass(frozen=True)
class DatasetManifest:
    """
    Provenance and reproducibility manifest for a prepared dataset bundle.

    Attributes:
        dataset_name: Logical dataset name.
        dataset_source: HF repository ID or ``"synthetic"``.
        dataset_revision: Pinned HF revision/commit hash if applicable.
        seed: Random seed used for generation or sampling.
        num_samples: Number of samples in the bundle.
        tokenizer_id: Model/tokenizer identifier used during tokenization.
        chat_template_sha256: Hash of the chat template string (if applied).
        preprocessing_config: Exact preprocessing options used.
        sample_ids: Ordered list of sample IDs in this bundle.
        samples_sha256: Canonical SHA-256 over all sample IDs and token sequences.
        created_at_utc: UTC ISO-8601 timestamp when the bundle was prepared.
    """

    dataset_name: str
    dataset_source: str
    dataset_revision: str | None
    seed: int
    num_samples: int
    tokenizer_id: str
    chat_template_sha256: str | None
    preprocessing_config: dict[str, Any]
    sample_ids: list[str]
    samples_sha256: str
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        """Serializes manifest to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DatasetManifest":
        """Reconstructs a ``DatasetManifest`` from a JSON dictionary."""
        return cls(
            dataset_name=str(payload["dataset_name"]),
            dataset_source=str(payload["dataset_source"]),
            dataset_revision=payload.get("dataset_revision"),
            seed=int(payload["seed"]),
            num_samples=int(payload["num_samples"]),
            tokenizer_id=str(payload["tokenizer_id"]),
            chat_template_sha256=payload.get("chat_template_sha256"),
            preprocessing_config=dict(payload.get("preprocessing_config", {})),
            sample_ids=[str(s) for s in payload.get("sample_ids", [])],
            samples_sha256=str(payload["samples_sha256"]),
            created_at_utc=str(payload["created_at_utc"]),
        )


@dataclass(frozen=True)
class DatasetBundle:
    """Prepared dataset samples paired with their provenance manifest."""

    manifest: DatasetManifest
    samples: list[BenchmarkSample]


def compute_samples_sha256(samples: Sequence[BenchmarkSample]) -> str:
    """
    Computes a canonical SHA-256 digest over sample IDs, token IDs, and lengths.

    Args:
        samples: Ordered sequence of ``BenchmarkSample`` objects.

    Returns:
        Hex-encoded SHA-256 hash string.
    """
    canonical = [
        {
            "sample_id": s.sample_id,
            "prompt_token_ids": s.prompt_token_ids,
            "max_new_tokens": s.max_new_tokens,
            "batch_size": s.batch_size,
        }
        for s in samples
    ]
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def chat_template_digest(tokenizer: Any) -> str | None:
    """Returns SHA-256 of a tokenizer's chat template if present."""
    template = getattr(tokenizer, "chat_template", None)
    if template is None:
        inner = getattr(tokenizer, "_tokenizer", None)
        template = getattr(inner, "chat_template", None) if inner is not None else None
    if not template:
        return None
    return hashlib.sha256(str(template).encode("utf-8")).hexdigest()[:16]


def format_chat_prompt(
    tokenizer: Any,
    messages: Sequence[dict[str, str]],
) -> str:
    """
    Formats a list of chat messages consistently using the tokenizer's chat template.

    Falls back to a deterministic plain-text role transcript if the tokenizer
    does not expose ``apply_chat_template``.

    Args:
        tokenizer: Model tokenizer (or mock tokenizer in unit tests).
        messages: Sequence of ``{"role": ..., "content": ...}`` dicts.

    Returns:
        Formatted prompt string ready for tokenization.
    """
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn):
        try:
            rendered = apply_fn(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if isinstance(rendered, str):
                return rendered
        except TypeError:
            try:
                rendered = apply_fn(
                    list(messages),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if isinstance(rendered, str):
                    return rendered
            except Exception:
                pass
        except Exception:
            pass

    lines = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
    lines.append("assistant:")
    return "\n".join(lines)


def cache_key_for_config(dataset_name: str, config: dict[str, Any]) -> str:
    """Computes a stable cache filename stem for a dataset preprocessing config."""
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    return f"{dataset_name}_{digest}"


def save_cached_bundle(
    bundle: DatasetBundle,
    cache_dir: Path,
    cache_key: str,
) -> tuple[Path, Path]:
    """
    Saves a prepared dataset bundle (manifest JSON + samples JSONL) to disk.

    Args:
        bundle: Prepared ``DatasetBundle``.
        cache_dir: Directory where cache files are stored.
        cache_key: Cache key prefix.

    Returns:
        Tuple of ``(manifest_path, samples_path)``.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / f"{cache_key}.manifest.json"
    samples_path = cache_dir / f"{cache_key}.samples.jsonl"

    with samples_path.open("w", encoding="utf-8") as fh:
        for sample in bundle.samples:
            fh.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")

    manifest_path.write_text(
        json.dumps(bundle.manifest.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest_path, samples_path


def load_cached_bundle(cache_dir: Path, cache_key: str) -> DatasetBundle | None:
    """
    Loads and verifies a cached dataset bundle if present and valid.

    Args:
        cache_dir: Directory where cache files are stored.
        cache_key: Cache key prefix.

    Returns:
        Verified ``DatasetBundle`` if cached and hash-valid, else ``None``.
    """
    manifest_path = cache_dir / f"{cache_key}.manifest.json"
    samples_path = cache_dir / f"{cache_key}.samples.jsonl"
    if not manifest_path.exists() or not samples_path.exists():
        return None

    try:
        manifest = DatasetManifest.from_dict(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
        samples: list[BenchmarkSample] = []
        with samples_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    samples.append(BenchmarkSample.from_dict(json.loads(line)))
        if compute_samples_sha256(samples) != manifest.samples_sha256:
            return None
        return DatasetBundle(manifest=manifest, samples=samples)
    except Exception:
        return None


def utc_now_iso() -> str:
    """Returns current UTC timestamp formatted in ISO-8601."""
    return datetime.now(timezone.utc).isoformat()
