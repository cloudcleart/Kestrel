"""Abstract InferenceEngineAdapter contract and shared model-resolution helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from benchmarks.metrics.latency import RequestTimingTrace
from benchmarks.metrics.memory import KvCacheStats, MemoryReport, MemorySnapshot


@dataclass(frozen=True)
class EngineMetadata:
    """
    Explicit architectural metadata declaring an engine's backend stack.

    Ensures benchmark reports clearly identify weight format, quantization,
    attention/linear backends, KV cache implementation, and custom kernels.

    Attributes:
        engine_id: Canonical benchmark identifier (e.g. ``"kestrel-paged"``).
        display_name: Human-readable label for tables and charts.
        engine_family: High-level family (``"kestrel"`` or ``"mlx-lm"``).
        weight_format: Storage representation of model weights.
        quantization_bits: Quantization bit-width (e.g. ``4``), or ``None``.
        quantization_group_size: Quantization group size (e.g. ``128``), or ``None``.
        attention_backend: Attention kernel / dispatch path used during inference.
        linear_backend: Linear projection kernel used during inference.
        kv_cache_type: KV cache container type and configuration.
        custom_kernels: Tuple of Kestrel custom Metal kernel names exercised.
        supports_kv_cache: Whether the engine maintains an incremental KV cache.
        supports_logits_to_keep: Whether prefill can compute only trailing logits.
        notes: Optional caveats or architectural details.
    """

    engine_id: str
    display_name: str
    engine_family: str
    weight_format: str
    quantization_bits: int | None
    quantization_group_size: int | None
    attention_backend: str
    linear_backend: str
    kv_cache_type: str
    custom_kernels: tuple[str, ...]
    supports_kv_cache: bool = True
    supports_logits_to_keep: bool = True
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serializes engine metadata to a JSON-compatible dictionary."""
        data = asdict(self)
        data["custom_kernels"] = list(self.custom_kernels)
        return data


@dataclass
class PrefillOutput:
    """
    Result of one controlled prefill step producing the first output token.

    Attributes:
        token_id: Greedily sampled first output token ID.
        forward_ns: Synchronized prefill forward (+ fused argmax) time in ns.
        sample_ns: Separate sampling time in ns (0 when fused into forward eval).
        logits: Optional last-token logits ``(V,)`` when ``return_logits=True``.
    """

    token_id: int
    forward_ns: int
    sample_ns: int = 0
    logits: Any | None = None


@dataclass
class DecodeOutput:
    """
    Result of one controlled single-token decode step.

    Attributes:
        token_id: Greedily sampled next output token ID.
        forward_ns: Synchronized decode forward (+ fused argmax) time in ns.
        sample_ns: Separate sampling time in ns (0 when fused into forward eval).
        logits: Optional logits ``(V,)`` when ``return_logits=True``.
    """

    token_id: int
    forward_ns: int
    sample_ns: int = 0
    logits: Any | None = None


@dataclass
class NativeGenerateResult:
    """
    Output and telemetry from an engine's native end-to-end generation path.

    Attributes:
        token_ids: Generated output token IDs (excluding prompt).
        text: Detokenized generated text (empty if detokenization skipped).
        trace: Raw nanosecond timing trace for the full request.
        kv_stats: KV cache statistics captured right before cache release.
        memory_report: Memory breakdown for the request.
        finish_reason: ``"length"`` or ``"stop"``.
    """

    token_ids: list[int]
    text: str
    trace: RequestTimingTrace
    kv_stats: KvCacheStats | None
    memory_report: MemoryReport
    finish_reason: str


def resolve_local_model_path(
    model_id: str,
    *,
    offline: bool = False,
) -> tuple[str, str, str | None]:
    """
    Resolves a model shortcut or HF repo ID to a local directory before timing load.

    Separating snapshot resolution from ``load_model()`` guarantees that network
    download time or Hub metadata checks are never counted as Model Loading Time.

    Args:
        model_id: Shortcut alias (e.g. ``"qwen3-0.6b"``), HF repo ID, or local path.
        offline: If True, disallow network access and require local cache hit.

    Returns:
        Tuple of ``(resolved_model_id, local_path_str, revision_sha_or_none)``.

    Raises:
        FileNotFoundError: If ``offline=True`` and the model is not cached locally.
    """
    from tiny_llm.models.registry import shortcut_name_to_full_name

    resolved_id = shortcut_name_to_full_name(model_id)
    local_candidate = Path(resolved_id).expanduser()
    if local_candidate.exists():
        return resolved_id, str(local_candidate.resolve()), None

    import huggingface_hub

    try:
        snapshot_dir = huggingface_hub.snapshot_download(
            resolved_id,
            local_files_only=True,
        )
    except Exception as local_exc:
        if offline:
            raise FileNotFoundError(
                f"Model {resolved_id!r} is not present in the local Hugging Face "
                f"cache (offline mode enabled): {local_exc}"
            ) from local_exc
        snapshot_dir = huggingface_hub.snapshot_download(
            resolved_id,
            local_files_only=False,
        )

    snapshot_path = Path(snapshot_dir)
    revision = snapshot_path.name if snapshot_path.parent.name == "snapshots" else None
    return resolved_id, str(snapshot_path), revision


class InferenceEngineAdapter(ABC):
    """
    Uniform interface allowing all inference engines to run under one benchmark harness.
    """

    @property
    @abstractmethod
    def metadata(self) -> EngineMetadata:
        """Returns backend capability and custom-kernel metadata."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Returns the resolved full model identifier."""

    @property
    @abstractmethod
    def model_revision(self) -> str | None:
        """Returns the Hugging Face snapshot revision hash if available."""

    @property
    @abstractmethod
    def model_load_time_ms(self) -> float | None:
        """Returns measured model load & materialization time in milliseconds."""

    @property
    @abstractmethod
    def model_weight_bytes(self) -> int | None:
        """Returns measured resident MLX active memory attributed to model weights."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Returns the loaded model's vocabulary size."""

    @property
    @abstractmethod
    def eos_token_ids(self) -> set[int]:
        """Returns the set of end-of-sequence token IDs for the loaded tokenizer."""

    @property
    @abstractmethod
    def special_token_ids(self) -> set[int]:
        """Returns all special token IDs to exclude from synthetic random prompts."""

    @property
    @abstractmethod
    def max_position_embeddings(self) -> int:
        """Returns the model's maximum configured context length."""

    @property
    @abstractmethod
    def model_config(self) -> dict[str, Any]:
        """Returns model architecture configuration fields."""

    @property
    @abstractmethod
    def tokenizer(self) -> Any:
        """Returns the loaded tokenizer instance."""

    @abstractmethod
    def load_model(
        self,
        model_id: str,
        *,
        device: str = "gpu",
        offline: bool = False,
    ) -> float:
        """
        Loads and materializes the model weights on the target device.

        Must exclude Hugging Face download time from the measured load duration.

        Args:
            model_id: Model alias, HF repo ID, or local snapshot path.
            device: Execution device (``"gpu"`` or ``"cpu"``).
            offline: Require locally cached model weights only.

        Returns:
            Model loading and weight materialization time in milliseconds.
        """

    @abstractmethod
    def tokenize(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        """
        Encodes input text into token IDs using the loaded tokenizer.

        Args:
            text: Input string.
            add_special_tokens: Whether to insert special BOS/EOS tokens.

        Returns:
            List of integer token IDs.
        """

    @abstractmethod
    def detokenize(self, token_ids: Sequence[int]) -> str:
        """
        Decodes token IDs back into text.

        Args:
            token_ids: Sequence of integer token IDs.

        Returns:
            Decoded string.
        """

    @abstractmethod
    def create_cache(self) -> Any:
        """Creates a fresh per-request KV cache object for this engine."""

    @abstractmethod
    def prefill(
        self,
        token_ids: Sequence[int],
        cache: Any,
        *,
        logits_to_keep: int | None = 1,
        return_logits: bool = False,
    ) -> PrefillOutput:
        """
        Runs controlled prefill over ``token_ids`` and produces the first output token.

        Args:
            token_ids: Input prompt token IDs.
            cache: Request KV cache created by ``create_cache()``.
            logits_to_keep: Number of trailing positions for which to compute logits
                (default ``1`` for normal inference).
            return_logits: When True, also return the last-token logits array for
                correctness evaluation (never set during performance benchmarks).

        Returns:
            ``PrefillOutput`` with first token ID and synchronized timings.
        """

    @abstractmethod
    def decode(
        self,
        token_id: int,
        offset: int,
        cache: Any,
        *,
        return_logits: bool = False,
    ) -> DecodeOutput:
        """
        Runs one controlled autoregressive decode step.

        Args:
            token_id: Previously emitted token ID to feed as next input.
            offset: Number of tokens already stored in the KV cache.
            cache: Request KV cache.
            return_logits: When True, return logits for correctness checks.

        Returns:
            ``DecodeOutput`` with next token ID and synchronized timings.
        """

    @abstractmethod
    def generate(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_new_tokens: int,
        ignore_eos: bool = True,
        cache: Any | None = None,
        detokenize_output: bool = True,
    ) -> NativeGenerateResult:
        """
        Runs the engine's native end-to-end generation loop.

        Preserves the engine's real scheduling and async/pipelining behavior.

        Args:
            prompt_tokens: Prompt token IDs.
            max_new_tokens: Maximum number of tokens to generate.
            ignore_eos: If True, continue decoding until ``max_new_tokens`` even
                if an EOS token is sampled.
            cache: Optional pre-created cache handle.
            detokenize_output: Whether to detokenize output tokens and measure
                detokenization overhead.

        Returns:
            ``NativeGenerateResult`` containing tokens, text, raw trace, and memory.
        """

    @abstractmethod
    def reset_cache(self, cache: Any, *, reset_pools: bool = False) -> None:
        """
        Releases a request's cache resources and optionally resets backing pools.

        Args:
            cache: Cache object returned by ``create_cache()``.
            reset_pools: When True, also reset reusable physical page pools so
                subsequent measurements capture cold pool allocation/growth.
        """

    @abstractmethod
    def get_memory_stats(self) -> MemorySnapshot:
        """Captures current MLX allocator memory and process RSS."""

    @abstractmethod
    def get_kv_cache_stats(self, cache: Any) -> KvCacheStats:
        """Inspects current KV cache allocation, occupancy, fragmentation, and copies."""

    @abstractmethod
    def cleanup(self) -> None:
        """Releases model references and clears allocator caches."""
