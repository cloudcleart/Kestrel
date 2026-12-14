"""Dataset loaders, token-length bucketing, and reproducible local caching."""

from .base import (
    BenchmarkSample,
    DatasetBundle,
    DatasetManifest,
    DatasetUnavailableError,
    TOKEN_LENGTH_BUCKETS,
    assign_length_bucket,
    compute_samples_sha256,
    default_dataset_cache_dir,
    format_chat_prompt,
    load_cached_bundle,
    save_cached_bundle,
)
from .longbench import LONGBENCH_DATASET_ID, LONGBENCH_SUBSETS, load_longbench_dataset
from .sharegpt import SHAREGPT_DATASET_ID, load_sharegpt_dataset
from .synthetic import (
    STANDARD_SYNTHETIC_MATRIX,
    SyntheticCase,
    build_synthetic_bundle,
    filter_feasible_cases,
    generate_synthetic_tokens,
)

__all__ = [
    "BenchmarkSample",
    "DatasetBundle",
    "DatasetManifest",
    "DatasetUnavailableError",
    "LONGBENCH_DATASET_ID",
    "LONGBENCH_SUBSETS",
    "SHAREGPT_DATASET_ID",
    "STANDARD_SYNTHETIC_MATRIX",
    "SyntheticCase",
    "TOKEN_LENGTH_BUCKETS",
    "assign_length_bucket",
    "build_synthetic_bundle",
    "compute_samples_sha256",
    "default_dataset_cache_dir",
    "filter_feasible_cases",
    "format_chat_prompt",
    "generate_synthetic_tokens",
    "load_cached_bundle",
    "load_longbench_dataset",
    "load_sharegpt_dataset",
    "save_cached_bundle",
]
