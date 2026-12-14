"""Kestrel inference engine adapters (Reference, Fused, Paged, Paged Custom Linear)."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
import gc
import time
from typing import Any, Sequence

from benchmarks.adapters.base import (
    DecodeOutput,
    EngineMetadata,
    InferenceEngineAdapter,
    NativeGenerateResult,
    PrefillOutput,
    resolve_local_model_path,
)
from benchmarks.metrics.latency import RequestTimingTrace
from benchmarks.metrics.memory import (
    KvCacheStats,
    MemoryReport,
    MemorySnapshot,
    capture_memory_snapshot,
    compute_kv_fragmentation,
    compute_memory_amplification,
    reset_mlx_peak_memory,
)

KESTREL_VARIANTS: tuple[str, ...] = (
    "kestrel-reference",
    "kestrel-fused",
    "kestrel-paged",
    "kestrel-paged-custom-linear",
)


def _extract_model_config(mlx_model: Any) -> dict[str, Any]:
    """Extracts standard architecture fields from an MLX model's args object."""
    args = getattr(mlx_model, "args", None)
    if args is None:
        return {}
    keys = (
        "model_type",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "intermediate_size",
        "vocab_size",
        "max_position_embeddings",
        "rope_theta",
        "tie_word_embeddings",
        "rms_norm_eps",
    )
    config: dict[str, Any] = {}
    for key in keys:
        if hasattr(args, key):
            config[key] = getattr(args, key)
    embed = getattr(getattr(mlx_model, "model", None), "embed_tokens", None)
    if embed is not None:
        config["quantization_bits"] = getattr(embed, "bits", None)
        config["quantization_group_size"] = getattr(embed, "group_size", None)
    return config


def _extract_eos_ids(tokenizer: Any) -> set[int]:
    """Extracts all EOS token IDs from an MLX-LM tokenizer wrapper."""
    eos_ids = getattr(tokenizer, "eos_token_ids", None)
    if eos_ids is not None:
        return {int(x) for x in eos_ids}
    eos_id = getattr(tokenizer, "eos_token_id", None)
    return {int(eos_id)} if eos_id is not None else set()


def _extract_special_ids(tokenizer: Any) -> set[int]:
    """Extracts special token IDs to avoid in synthetic random token sequences."""
    special: set[int] = set(_extract_eos_ids(tokenizer))
    for attr in ("bos_token_id", "pad_token_id", "unk_token_id", "sep_token_id", "cls_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int) and val >= 0:
            special.add(val)
    all_special = getattr(tokenizer, "all_special_ids", None)
    if all_special is not None:
        for val in all_special:
            if isinstance(val, int) and val >= 0:
                special.add(val)
    inner = getattr(tokenizer, "_tokenizer", None)
    if inner is not None:
        inner_special = getattr(inner, "all_special_ids", None)
        if inner_special is not None:
            for val in inner_special:
                if isinstance(val, int) and val >= 0:
                    special.add(val)
    return special


def _eval_kestrel_weights(model: Any) -> None:
    """Forces MLX materialization of all weight tensors owned by a Kestrel model."""
    import mlx.core as mx

    arrays: list[Any] = []

    def collect(obj: Any) -> None:
        if obj is None:
            return
        if isinstance(obj, mx.array):
            arrays.append(obj)
            return
        for attr in ("weight", "scales", "biases"):
            val = getattr(obj, attr, None)
            if isinstance(val, mx.array):
                arrays.append(val)

    collect(getattr(model, "embedding", None))
    collect(getattr(getattr(model, "embedding", None), "weight", None))
    collect(getattr(model, "norm", None))
    collect(getattr(model, "w_lm_head", None))
    for layer in getattr(model, "layers_inner", getattr(model, "layers", [])):
        collect(getattr(layer, "input_layernorm", None))
        collect(getattr(layer, "post_attention_layernorm", None))
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            for attr in ("wq", "wk", "wv", "wo", "q_norm", "k_norm"):
                collect(getattr(attn, attr, None))
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            for attr in ("w_gate", "w_up", "w_down", "w_router"):
                collect(getattr(mlp, attr, None))

    if arrays:
        mx.eval(*arrays)
        mx.synchronize()


@dataclass
class _ReferenceSequenceState:
    """Lightweight token-history holder for KV-cacheless Qwen3ReferenceModel."""

    tokens: list[int] = field(default_factory=list)


class _KestrelBaseAdapter(InferenceEngineAdapter):
    """Shared base implementation for all Kestrel model tiers."""

    def __init__(self) -> None:
        self._model: Any = None
        self._tokenizer: Any = None
        self._model_id: str = ""
        self._model_revision: str | None = None
        self._model_config: dict[str, Any] = {}
        self._load_time_ms: float | None = None
        self._model_weight_bytes: int | None = None
        self._device: str = "gpu"
        self._eos_ids: set[int] = set()
        self._special_ids: set[int] = set()
        self._metadata: EngineMetadata = self._build_metadata(None, None)

    @abstractmethod
    def _build_metadata(
        self, quant_bits: int | None, quant_group_size: int | None
    ) -> EngineMetadata:
        """Constructs backend metadata once quantization parameters are known."""

    @abstractmethod
    def _instantiate_kestrel_model(self, resolved_id: str, mlx_model: Any) -> Any:
        """Wraps loaded MLX weights into the target Kestrel model tier."""

    @property
    def metadata(self) -> EngineMetadata:
        return self._metadata

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_revision(self) -> str | None:
        return self._model_revision

    @property
    def model_load_time_ms(self) -> float | None:
        return self._load_time_ms

    @property
    def model_weight_bytes(self) -> int | None:
        return self._model_weight_bytes

    @property
    def vocab_size(self) -> int:
        return int(self._model_config.get("vocab_size", 0))

    @property
    def eos_token_ids(self) -> set[int]:
        return set(self._eos_ids)

    @property
    def special_token_ids(self) -> set[int]:
        return set(self._special_ids)

    @property
    def max_position_embeddings(self) -> int:
        return int(self._model_config.get("max_position_embeddings", 32768))

    @property
    def model_config(self) -> dict[str, Any]:
        return dict(self._model_config)

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    def _stream(self) -> Any:
        import mlx.core as mx

        return mx.gpu if self._device == "gpu" else mx.cpu

    def load_model(
        self,
        model_id: str,
        *,
        device: str = "gpu",
        offline: bool = False,
    ) -> float:
        """
        Loads weights from local snapshot and constructs the Kestrel model tier.

        Download/snapshot resolution happens strictly outside the timed region.
        """
        import mlx.core as mx
        from mlx_lm import load as mlx_load

        self._device = device
        resolved_id, local_path, revision = resolve_local_model_path(
            model_id, offline=offline
        )
        self._model_id = resolved_id
        self._model_revision = revision

        gc.collect()
        mx.clear_cache()
        mx.synchronize()
        before_active = int(mx.get_active_memory())

        t0 = time.perf_counter_ns()
        mlx_model, tokenizer = mlx_load(local_path)
        self._model_config = _extract_model_config(mlx_model)
        with mx.stream(self._stream()):
            kestrel_model = self._instantiate_kestrel_model(resolved_id, mlx_model)
            _eval_kestrel_weights(kestrel_model)
        t1 = time.perf_counter_ns()

        # Drop temporary reference when the tier does not retain mlx_model (e.g., Reference).
        if not hasattr(kestrel_model, "mlx_model"):
            del mlx_model
            gc.collect()
            mx.clear_cache()
            mx.synchronize()

        after_active = int(mx.get_active_memory())
        self._model = kestrel_model
        self._tokenizer = tokenizer
        self._eos_ids = _extract_eos_ids(tokenizer)
        self._special_ids = _extract_special_ids(tokenizer)
        self._load_time_ms = (t1 - t0) / 1_000_000.0
        self._model_weight_bytes = max(0, after_active - before_active)
        self._metadata = self._build_metadata(
            self._model_config.get("quantization_bits"),
            self._model_config.get("quantization_group_size"),
        )
        return self._load_time_ms

    def tokenize(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        if self._tokenizer is None:
            raise RuntimeError("Model must be loaded before tokenize()")
        return [
            int(t)
            for t in self._tokenizer.encode(
                text, add_special_tokens=add_special_tokens
            )
        ]

    def detokenize(self, token_ids: Sequence[int]) -> str:
        if self._tokenizer is None:
            raise RuntimeError("Model must be loaded before detokenize()")
        return str(self._tokenizer.decode([int(t) for t in token_ids]))

    def create_cache(self) -> Any:
        if self._model is None:
            raise RuntimeError("Model must be loaded before create_cache()")
        return self._model.create_kv_cache()

    def prefill(
        self,
        token_ids: Sequence[int],
        cache: Any,
        *,
        logits_to_keep: int | None = 1,
        return_logits: bool = False,
    ) -> PrefillOutput:
        import mlx.core as mx

        if self._model is None:
            raise RuntimeError("Model must be loaded before prefill()")
        tokens = mx.array([list(token_ids)], dtype=mx.int32)
        mx.eval(tokens)
        mx.synchronize()

        with mx.stream(self._stream()):
            t0 = time.perf_counter_ns()
            output_logits = self._model(
                tokens, 0, cache, logits_to_keep=logits_to_keep
            )
            last_logits = output_logits[:, -1, :]
            next_token = mx.argmax(last_logits, axis=-1)
            if return_logits:
                mx.eval(next_token, last_logits)
            else:
                mx.eval(next_token)
            mx.synchronize()
            t1 = time.perf_counter_ns()

        token_id = int(next_token.item())
        return PrefillOutput(
            token_id=token_id,
            forward_ns=t1 - t0,
            sample_ns=0,
            logits=last_logits[0] if return_logits else None,
        )

    def decode(
        self,
        token_id: int,
        offset: int,
        cache: Any,
        *,
        return_logits: bool = False,
    ) -> DecodeOutput:
        import mlx.core as mx

        if self._model is None:
            raise RuntimeError("Model must be loaded before decode()")
        token_arr = mx.array([[int(token_id)]], dtype=mx.int32)
        mx.eval(token_arr)
        mx.synchronize()

        with mx.stream(self._stream()):
            t0 = time.perf_counter_ns()
            output_logits = self._model(token_arr, offset, cache, logits_to_keep=1)
            last_logits = output_logits[:, -1, :]
            next_token = mx.argmax(last_logits, axis=-1)
            if return_logits:
                mx.eval(next_token, last_logits)
            else:
                mx.eval(next_token)
            mx.synchronize()
            t1 = time.perf_counter_ns()

        next_id = int(next_token.item())
        return DecodeOutput(
            token_id=next_id,
            forward_ns=t1 - t0,
            sample_ns=0,
            logits=last_logits[0] if return_logits else None,
        )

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
        Runs Kestrel's native single-request synchronous generation loop.

        Mirrors ``tiny_llm.runtime.generate._greedy_step`` without stdout printing
        so benchmark logging never pollutes forward latency.
        """
        import mlx.core as mx

        if self._model is None:
            raise RuntimeError("Model must be loaded before generate()")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")

        owns_cache = cache is None
        kv_cache = self.create_cache() if owns_cache else cache
        prompt_list = [int(t) for t in prompt_tokens]
        prompt_arr = mx.array([prompt_list], dtype=mx.int32)
        mx.eval(prompt_arr)
        mx.synchronize()
        reset_mlx_peak_memory()

        token_ids: list[int] = []
        token_timestamps_ns: list[int] = []
        decode_forward_ns: list[int] = []
        finish_reason = "length"
        kv_stats: KvCacheStats | None = None

        try:
            with mx.stream(self._stream()):
                req_start_ns = time.perf_counter_ns()
                offset = 0

                # Prefill (produces first output token)
                p0 = time.perf_counter_ns()
                logits = self._model(prompt_arr, offset, kv_cache, logits_to_keep=1)
                token = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32)
                mx.eval(token)
                mx.synchronize()
                p1 = time.perf_counter_ns()

                first_id = int(token.item())
                offset += len(prompt_list)

                if not ignore_eos and first_id in self._eos_ids:
                    finish_reason = "stop"
                else:
                    token_ids.append(first_id)
                    token_timestamps_ns.append(p1)

                    for _ in range(max_new_tokens - 1):
                        d0 = time.perf_counter_ns()
                        logits = self._model(
                            token.reshape(1, 1), offset, kv_cache, logits_to_keep=1
                        )
                        token = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32)
                        mx.eval(token)
                        mx.synchronize()
                        d1 = time.perf_counter_ns()
                        next_id = int(token.item())
                        offset += 1
                        if not ignore_eos and next_id in self._eos_ids:
                            finish_reason = "stop"
                            break
                        token_ids.append(next_id)
                        token_timestamps_ns.append(d1)
                        decode_forward_ns.append(d1 - d0)

                detok_start = time.perf_counter_ns()
                text = self.detokenize(token_ids) if detokenize_output and token_ids else ""
                detok_end = time.perf_counter_ns()
                req_end_ns = detok_end

            kv_stats = self.get_kv_cache_stats(kv_cache)
            snap = self.get_memory_stats()
        finally:
            if owns_cache:
                self.reset_cache(kv_cache, reset_pools=False)

        inference_delta = (
            None
            if snap.peak_bytes is None or self._model_weight_bytes is None
            else max(0, snap.peak_bytes - self._model_weight_bytes)
        )
        memory_report = MemoryReport(
            model_weight_bytes=self._model_weight_bytes,
            peak_memory_bytes=snap.peak_bytes,
            inference_delta_bytes=inference_delta,
            active_memory_bytes=snap.active_bytes,
            mlx_cache_memory_bytes=snap.cache_bytes,
            process_rss_bytes=snap.process_rss_bytes,
            kv_cache=kv_stats,
            na_reasons=snap.na_reasons,
        )
        trace = RequestTimingTrace(
            request_start_ns=req_start_ns,
            request_end_ns=req_end_ns,
            input_tokens=len(prompt_list),
            output_tokens=len(token_ids),
            token_timestamps_ns=token_timestamps_ns,
            tokenize_ns=0,
            prefill_forward_ns=p1 - p0,
            prefill_sample_ns=0,
            decode_forward_ns=decode_forward_ns,
            decode_sample_ns=[0] * len(decode_forward_ns),
            detokenize_ns=detok_end - detok_start,
            model_load_ns=(
                None
                if self._load_time_ms is None
                else int(self._load_time_ms * 1_000_000)
            ),
        )
        return NativeGenerateResult(
            token_ids=token_ids,
            text=text,
            trace=trace,
            kv_stats=kv_stats,
            memory_report=memory_report,
            finish_reason=finish_reason,
        )

    def reset_cache(self, cache: Any, *, reset_pools: bool = False) -> None:
        if isinstance(cache, list):
            for layer_cache in cache:
                release = getattr(layer_cache, "release", None)
                if callable(release):
                    release()
        if reset_pools and self._model is not None:
            import mlx.core as mx

            mx.synchronize()
            for pool in getattr(self._model, "page_pools", ()):
                pool.reset()

    def get_memory_stats(self) -> MemorySnapshot:
        return capture_memory_snapshot(synchronize=True)

    def get_kv_cache_stats(self, cache: Any) -> KvCacheStats:
        if not isinstance(cache, list) or not cache:
            return KvCacheStats(
                cache_type=self._metadata.kv_cache_type,
                na_reasons={"kv_cache": "No active layer caches"},
            )

        first = cache[0]
        # Paged KV cache path
        if hasattr(first, "pool") and hasattr(first, "page_ids"):
            pools = getattr(self._model, "page_pools", None) or [
                c.pool for c in cache if getattr(c, "pool", None) is not None
            ]
            allocated_bytes = sum(int(getattr(p, "storage_nbytes", 0)) for p in pools)
            capacity_pages = sum(int(getattr(p, "capacity", 0)) for p in pools)
            live_pages = sum(len(getattr(c, "page_ids", ())) for c in cache)
            page_size = int(getattr(first, "page_size", 0))
            allocation_count = sum(
                int(getattr(p, "num_allocated_pages", 0))
                + int(getattr(p, "reused_page_allocations", 0))
                for p in pools
            )
            growth_count = sum(int(getattr(p, "storage_growths", 0)) for p in pools)
            copied_bytes = sum(
                int(getattr(p, "copied_bytes_on_growth", 0)) for p in pools
            )

            used_bytes = 0
            for layer_cache, pool in zip(cache, pools):
                cap = int(getattr(pool, "capacity", 0))
                storage = int(getattr(pool, "storage_nbytes", 0))
                if cap > 0 and page_size > 0:
                    bytes_per_slot = storage // (cap * page_size)
                    used_bytes += int(getattr(layer_cache, "offset", 0)) * bytes_per_slot

            return KvCacheStats(
                cache_type="kestrel_paged",
                allocated_bytes=allocated_bytes,
                used_bytes=used_bytes,
                internal_fragmentation=compute_kv_fragmentation(
                    allocated_bytes, used_bytes
                ),
                memory_amplification=compute_memory_amplification(
                    allocated_bytes, used_bytes
                ),
                allocation_count=allocation_count,
                growth_count=growth_count,
                copied_bytes=copied_bytes,
                live_pages=live_pages,
                capacity_pages=capacity_pages,
                page_size=page_size,
            )

        # Dense TinyKvFullCache path
        allocated_bytes = 0
        used_bytes = 0
        for layer_cache in cache:
            kv = getattr(layer_cache, "key_values", None)
            if kv is not None:
                k, v = kv
                layer_bytes = int(k.nbytes) + int(v.nbytes)
                allocated_bytes += layer_bytes
                used_bytes += layer_bytes

        # TinyKvFullCache concatenates on every decode step, so each append reallocates.
        offset = int(getattr(first, "offset", 0))
        return KvCacheStats(
            cache_type="kestrel_dense_full",
            allocated_bytes=allocated_bytes,
            used_bytes=used_bytes,
            internal_fragmentation=compute_kv_fragmentation(allocated_bytes, used_bytes),
            memory_amplification=compute_memory_amplification(allocated_bytes, used_bytes),
            allocation_count=None,
            growth_count=None,
            copied_bytes=None,
            na_reasons={
                "allocation_count": (
                    "TinyKvFullCache reallocates via mx.concat on every append "
                    f"(not tracked per-object; offset={offset})"
                ),
                "growth_count": "TinyKvFullCache grows via mx.concat on every decode step",
                "copied_bytes": "TinyKvFullCache does not expose a cumulative copy counter",
            },
        )

    def cleanup(self) -> None:
        self._model = None
        self._tokenizer = None
        gc.collect()
        try:
            import mlx.core as mx

            mx.clear_cache()
            mx.synchronize()
        except Exception:
            pass


class KestrelReferenceAdapter(_KestrelBaseAdapter):
    """Adapter for Kestrel's Week 1 readable ``Qwen3ReferenceModel`` (no KV cache)."""

    def _build_metadata(
        self, quant_bits: int | None, quant_group_size: int | None
    ) -> EngineMetadata:
        return EngineMetadata(
            engine_id="kestrel-reference",
            display_name="Kestrel Reference",
            engine_family="kestrel",
            weight_format="Dequantized BF16 dense (from W4 checkpoint)",
            quantization_bits=quant_bits,
            quantization_group_size=quant_group_size,
            attention_backend="Kestrel readable grouped SDPA (FP32 accumulation, MLX ops)",
            linear_backend="Kestrel basics.linear (mx.matmul BF16 dense)",
            kv_cache_type="None (full sequence recompute every decode step)",
            custom_kernels=(),
            supports_kv_cache=False,
            supports_logits_to_keep=False,
            notes="Week 1 teaching reference: dequantizes weights and recomputes full prefix.",
        )

    def _instantiate_kestrel_model(self, resolved_id: str, mlx_model: Any) -> Any:
        from tiny_llm.models import dispatch_model

        return dispatch_model(resolved_id, mlx_model, week=1)

    def create_cache(self) -> Any:
        return _ReferenceSequenceState()

    def prefill(
        self,
        token_ids: Sequence[int],
        cache: Any,
        *,
        logits_to_keep: int | None = 1,
        return_logits: bool = False,
    ) -> PrefillOutput:
        import mlx.core as mx

        if self._model is None:
            raise RuntimeError("Model must be loaded before prefill()")
        state: _ReferenceSequenceState = cache
        state.tokens = [int(t) for t in token_ids]
        tokens = mx.array([state.tokens], dtype=mx.int32)
        mx.eval(tokens)
        mx.synchronize()

        with mx.stream(self._stream()):
            t0 = time.perf_counter_ns()
            output_logits = self._model(tokens)
            last_logits = output_logits[:, -1, :]
            next_token = mx.argmax(last_logits, axis=-1)
            if return_logits:
                mx.eval(next_token, last_logits)
            else:
                mx.eval(next_token)
            mx.synchronize()
            t1 = time.perf_counter_ns()

        return PrefillOutput(
            token_id=int(next_token.item()),
            forward_ns=t1 - t0,
            sample_ns=0,
            logits=last_logits[0] if return_logits else None,
        )

    def decode(
        self,
        token_id: int,
        offset: int,
        cache: Any,
        *,
        return_logits: bool = False,
    ) -> DecodeOutput:
        import mlx.core as mx

        if self._model is None:
            raise RuntimeError("Model must be loaded before decode()")
        state: _ReferenceSequenceState = cache
        state.tokens.append(int(token_id))
        tokens = mx.array([state.tokens], dtype=mx.int32)
        mx.eval(tokens)
        mx.synchronize()

        with mx.stream(self._stream()):
            t0 = time.perf_counter_ns()
            output_logits = self._model(tokens)
            last_logits = output_logits[:, -1, :]
            next_token = mx.argmax(last_logits, axis=-1)
            if return_logits:
                mx.eval(next_token, last_logits)
            else:
                mx.eval(next_token)
            mx.synchronize()
            t1 = time.perf_counter_ns()

        return DecodeOutput(
            token_id=int(next_token.item()),
            forward_ns=t1 - t0,
            sample_ns=0,
            logits=last_logits[0] if return_logits else None,
        )

    def generate(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_new_tokens: int,
        ignore_eos: bool = True,
        cache: Any | None = None,
        detokenize_output: bool = True,
    ) -> NativeGenerateResult:
        state = self.create_cache() if cache is None else cache
        reset_mlx_peak_memory()
        req_start_ns = time.perf_counter_ns()
        p_out = self.prefill(prompt_tokens, state)
        p_end_ns = time.perf_counter_ns()

        token_ids: list[int] = []
        token_timestamps_ns: list[int] = []
        decode_forward_ns: list[int] = []
        finish_reason = "length"

        if not ignore_eos and p_out.token_id in self._eos_ids:
            finish_reason = "stop"
        else:
            token_ids.append(p_out.token_id)
            token_timestamps_ns.append(p_end_ns)
            cur = p_out.token_id
            for step in range(max_new_tokens - 1):
                d_out = self.decode(cur, len(prompt_tokens) + step, state)
                d_end = time.perf_counter_ns()
                if not ignore_eos and d_out.token_id in self._eos_ids:
                    finish_reason = "stop"
                    break
                token_ids.append(d_out.token_id)
                token_timestamps_ns.append(d_end)
                decode_forward_ns.append(d_out.forward_ns)
                cur = d_out.token_id

        detok_start = time.perf_counter_ns()
        text = self.detokenize(token_ids) if detokenize_output and token_ids else ""
        detok_end = time.perf_counter_ns()
        snap = self.get_memory_stats()
        kv_stats = self.get_kv_cache_stats(state)
        inference_delta = (
            None
            if snap.peak_bytes is None or self._model_weight_bytes is None
            else max(0, snap.peak_bytes - self._model_weight_bytes)
        )
        return NativeGenerateResult(
            token_ids=token_ids,
            text=text,
            trace=RequestTimingTrace(
                request_start_ns=req_start_ns,
                request_end_ns=detok_end,
                input_tokens=len(prompt_tokens),
                output_tokens=len(token_ids),
                token_timestamps_ns=token_timestamps_ns,
                prefill_forward_ns=p_out.forward_ns,
                decode_forward_ns=decode_forward_ns,
                decode_sample_ns=[0] * len(decode_forward_ns),
                detokenize_ns=detok_end - detok_start,
                model_load_ns=(
                    None
                    if self._load_time_ms is None
                    else int(self._load_time_ms * 1_000_000)
                ),
            ),
            kv_stats=kv_stats,
            memory_report=MemoryReport(
                model_weight_bytes=self._model_weight_bytes,
                peak_memory_bytes=snap.peak_bytes,
                inference_delta_bytes=inference_delta,
                active_memory_bytes=snap.active_bytes,
                mlx_cache_memory_bytes=snap.cache_bytes,
                process_rss_bytes=snap.process_rss_bytes,
                kv_cache=kv_stats,
                na_reasons=snap.na_reasons,
            ),
            finish_reason=finish_reason,
        )

    def reset_cache(self, cache: Any, *, reset_pools: bool = False) -> None:
        if isinstance(cache, _ReferenceSequenceState):
            cache.tokens.clear()

    def get_kv_cache_stats(self, cache: Any) -> KvCacheStats:
        return KvCacheStats(
            cache_type="none",
            allocated_bytes=0,
            used_bytes=0,
            internal_fragmentation=None,
            memory_amplification=None,
            na_reasons={"kv_cache": "Qwen3ReferenceModel does not use a KV cache"},
        )


class KestrelFusedAdapter(_KestrelBaseAdapter):
    """Adapter for Kestrel's Week 2 ``Qwen3FusedModel`` (custom Metal kernels + dense KV)."""

    def __init__(self, checkpoint: str = "split-k") -> None:
        self._checkpoint = checkpoint
        super().__init__()

    def _build_metadata(
        self, quant_bits: int | None, quant_group_size: int | None
    ) -> EngineMetadata:
        return EngineMetadata(
            engine_id="kestrel-fused",
            display_name="Kestrel Fused",
            engine_family="kestrel",
            weight_format=f"W{quant_bits or 4} affine packed (group_size={quant_group_size or 128})",
            quantization_bits=quant_bits,
            quantization_group_size=quant_group_size,
            attention_backend=(
                "Kestrel Metal decode_attention (L<=2, S<=256); "
                "Kestrel readable grouped SDPA FP32 (>256 or prefill)"
            ),
            linear_backend=(
                f"Kestrel Metal quantized_matvec (<=8 rows) / "
                f"simd-matmul+split-k (prefill) [checkpoint={self._checkpoint}]"
            ),
            kv_cache_type="TinyKvFullCache (dense mx.concat per step)",
            custom_kernels=(
                "quantized_matmul (matvec/simd/split-k)",
                "rms_norm",
                "rope",
                "swiglu",
                "decode_attention (S<=256)",
            ),
            supports_kv_cache=True,
            supports_logits_to_keep=True,
            notes=(
                "Uses 100% Kestrel custom linear & fused kernels; falls back to "
                "FP32 grouped SDPA for prefill and contexts > 256."
            ),
        )

    def _instantiate_kestrel_model(self, resolved_id: str, mlx_model: Any) -> Any:
        from tiny_llm.models import dispatch_model

        return dispatch_model(
            resolved_id,
            mlx_model,
            week=2,
            checkpoint=self._checkpoint,
            use_mlx_quantized_linear=False,
        )


class KestrelPagedAdapter(_KestrelBaseAdapter):
    """Adapter for Kestrel's Week 3 default ``Qwen3PagedModel`` (paged KV + paged FlashAttention)."""

    def __init__(self, page_size: int = 128) -> None:
        self._page_size = page_size
        super().__init__()

    def _build_metadata(
        self, quant_bits: int | None, quant_group_size: int | None
    ) -> EngineMetadata:
        return EngineMetadata(
            engine_id="kestrel-paged",
            display_name="Kestrel Paged",
            engine_family="kestrel",
            weight_format=f"W{quant_bits or 4} affine packed (group_size={quant_group_size or 128})",
            quantization_bits=quant_bits,
            quantization_group_size=quant_group_size,
            attention_backend=(
                "Kestrel Metal paged_attention "
                "(paged_attention_decode_bf16_d128 + paged_attention_mma_bf16_d128)"
            ),
            linear_backend="MLX native mx.quantized_matmul (Qwen3PagedModel default)",
            kv_cache_type=f"TinyKvPagedCache (page_size={self._page_size}, shared layer pools)",
            custom_kernels=(
                "quantized_embedding",
                "rms_norm",
                "rope",
                "swiglu",
                "paged_cache_update",
                "paged_attention (decode + MMA FlashAttention prefill)",
            ),
            supports_kv_cache=True,
            supports_logits_to_keep=True,
            notes=(
                "Default Kestrel production model: uses Kestrel custom Metal kernels "
                "for embedding, RMSNorm, RoPE, SwiGLU, paged KV update, and paged "
                "FlashAttention, while dispatching dense linear projections to "
                "mx.quantized_matmul."
            ),
        )

    def _instantiate_kestrel_model(self, resolved_id: str, mlx_model: Any) -> Any:
        from tiny_llm.models import dispatch_model

        return dispatch_model(
            resolved_id,
            mlx_model,
            week=3,
            page_size=self._page_size,
            enable_paged_attention=True,
            use_mlx_quantized_linear=True,
        )


class KestrelPagedCustomLinearAdapter(_KestrelBaseAdapter):
    """Adapter for ``Qwen3PagedModel`` with Kestrel's custom Metal linear kernels enabled."""

    def __init__(self, page_size: int = 128) -> None:
        self._page_size = page_size
        super().__init__()

    def _build_metadata(
        self, quant_bits: int | None, quant_group_size: int | None
    ) -> EngineMetadata:
        return EngineMetadata(
            engine_id="kestrel-paged-custom-linear",
            display_name="Kestrel Paged (Custom Linear)",
            engine_family="kestrel",
            weight_format=f"W{quant_bits or 4} affine packed (group_size={quant_group_size or 128})",
            quantization_bits=quant_bits,
            quantization_group_size=quant_group_size,
            attention_backend=(
                "Kestrel Metal paged_attention "
                "(paged_attention_decode_bf16_d128 + paged_attention_mma_bf16_d128)"
            ),
            linear_backend="Kestrel Metal quantized_matvec / simd-matmul+split-k",
            kv_cache_type=f"TinyKvPagedCache (page_size={self._page_size}, shared layer pools)",
            custom_kernels=(
                "quantized_embedding",
                "quantized_matmul (matvec/simd/split-k)",
                "rms_norm",
                "rope",
                "swiglu",
                "paged_cache_update",
                "paged_attention (decode + MMA FlashAttention prefill)",
            ),
            supports_kv_cache=True,
            supports_logits_to_keep=True,
            notes=(
                "Full Kestrel custom Metal stack: paged KV/attention plus custom "
                "Metal quantized linear projections (use_mlx_quantized_linear=False)."
            ),
        )

    def _instantiate_kestrel_model(self, resolved_id: str, mlx_model: Any) -> Any:
        from tiny_llm.models import dispatch_model

        return dispatch_model(
            resolved_id,
            mlx_model,
            week=3,
            page_size=self._page_size,
            enable_paged_attention=True,
            use_mlx_quantized_linear=False,
        )
