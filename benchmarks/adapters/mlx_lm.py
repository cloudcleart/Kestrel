"""MLX-LM baseline adapter implementing Controlled and Native E2E paths."""

from __future__ import annotations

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
from benchmarks.adapters.kestrel import (
    _extract_eos_ids,
    _extract_model_config,
    _extract_special_ids,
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


def _dtype_nbytes(dtype: Any) -> int:
    """Returns byte width of an MLX dtype."""
    name = str(dtype)
    if "32" in name:
        return 4
    if "16" in name:
        return 2
    if "8" in name:
        return 1
    return 2


class MlxLmAdapter(InferenceEngineAdapter):
    """
    External baseline adapter backed by ``mlx-lm``.

    Implements both:
    - Controlled step-by-step ``prefill()`` / ``decode()`` with matching
      ``logits_to_keep=1`` and synchronous evaluation for apples-to-apples
      isolation against Kestrel.
    - Native E2E ``generate()`` invoking ``mlx_lm.generate.generate_step()``
      directly to preserve MLX-LM's real async pipelining and chunked prefill.
    """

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

    def _build_metadata(
        self, quant_bits: int | None, quant_group_size: int | None
    ) -> EngineMetadata:
        return EngineMetadata(
            engine_id="mlx-lm",
            display_name="MLX-LM (Baseline)",
            engine_family="mlx-lm",
            weight_format=f"W{quant_bits or 4} affine packed (group_size={quant_group_size or 128})",
            quantization_bits=quant_bits,
            quantization_group_size=quant_group_size,
            attention_backend="MLX native mx.fast.scaled_dot_product_attention",
            linear_backend="MLX native mx.quantized_matmul",
            kv_cache_type="mlx_lm.models.cache.KVCache (step=256 preallocated chunks)",
            custom_kernels=(),
            supports_kv_cache=True,
            supports_logits_to_keep=True,
            notes=(
                "External baseline. Controlled mode matches Kestrel's synchronous "
                "logits_to_keep=1 loop; Native E2E uses mlx_lm.generate.generate_step."
            ),
        )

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
        import mlx.core as mx
        from mlx.utils import tree_flatten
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
        model, tokenizer = mlx_load(local_path)
        params = [v for _, v in tree_flatten(model.parameters())]
        if params:
            mx.eval(*params)
        mx.synchronize()
        t1 = time.perf_counter_ns()

        after_active = int(mx.get_active_memory())
        self._model = model
        self._tokenizer = tokenizer
        self._model_config = _extract_model_config(model)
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
        from mlx_lm.models.cache import make_prompt_cache

        if self._model is None:
            raise RuntimeError("Model must be loaded before create_cache()")
        return make_prompt_cache(self._model)

    def _forward_with_logits_to_keep(
        self,
        tokens: Any,
        cache: Any,
        logits_to_keep: int | None,
    ) -> Any:
        if logits_to_keep is None:
            return self._model(tokens, cache=cache)
        hidden = self._model.model(tokens, cache=cache)
        hidden = hidden[:, -logits_to_keep:, :]
        if self._model.args.tie_word_embeddings:
            return self._model.model.embed_tokens.as_linear(hidden)
        return self._model.lm_head(hidden)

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
            output_logits = self._forward_with_logits_to_keep(
                tokens, cache, logits_to_keep
            )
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
        del offset  # MLX-LM KVCache tracks offset internally.
        token_arr = mx.array([[int(token_id)]], dtype=mx.int32)
        mx.eval(token_arr)
        mx.synchronize()

        with mx.stream(self._stream()):
            t0 = time.perf_counter_ns()
            output_logits = self._model(token_arr, cache=cache)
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
        """
        Runs MLX-LM's native ``generate_step`` generator with greedy sampling.

        Preserves MLX-LM's native chunked prefill and ``mx.async_eval`` pipelining.
        """
        import mlx.core as mx
        from mlx_lm.generate import generate_step

        if self._model is None:
            raise RuntimeError("Model must be loaded before generate()")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")

        kv_cache = self.create_cache() if cache is None else cache
        prompt_list = [int(t) for t in prompt_tokens]
        prompt_arr = mx.array(prompt_list, dtype=mx.int32)
        mx.eval(prompt_arr)
        mx.synchronize()
        reset_mlx_peak_memory()

        token_ids: list[int] = []
        token_timestamps_ns: list[int] = []
        finish_reason = "length"

        req_start_ns = time.perf_counter_ns()
        for tok, _logprobs in generate_step(
            prompt_arr,
            self._model,
            max_tokens=max_new_tokens,
            sampler=lambda x: mx.argmax(x, axis=-1),
            prompt_cache=kv_cache,
        ):
            ts = time.perf_counter_ns()
            token_int = int(tok)
            if not ignore_eos and token_int in self._eos_ids:
                finish_reason = "stop"
                break
            token_ids.append(token_int)
            token_timestamps_ns.append(ts)

        mx.synchronize()
        detok_start = time.perf_counter_ns()
        text = self.detokenize(token_ids) if detokenize_output and token_ids else ""
        detok_end = time.perf_counter_ns()
        req_end_ns = detok_end

        kv_stats = self.get_kv_cache_stats(kv_cache)
        snap = self.get_memory_stats()
        inference_delta = (
            None
            if snap.peak_bytes is None or self._model_weight_bytes is None
            else max(0, snap.peak_bytes - self._model_weight_bytes)
        )
        prefill_ns = (
            token_timestamps_ns[0] - req_start_ns
            if token_timestamps_ns
            else max(0, detok_start - req_start_ns)
        )
        decode_step_ns = [
            token_timestamps_ns[i] - token_timestamps_ns[i - 1]
            for i in range(1, len(token_timestamps_ns))
        ]
        trace = RequestTimingTrace(
            request_start_ns=req_start_ns,
            request_end_ns=req_end_ns,
            input_tokens=len(prompt_list),
            output_tokens=len(token_ids),
            token_timestamps_ns=token_timestamps_ns,
            tokenize_ns=0,
            prefill_forward_ns=prefill_ns,
            prefill_sample_ns=0,
            decode_forward_ns=decode_step_ns,
            decode_sample_ns=[0] * len(decode_step_ns),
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
        del reset_pools
        if isinstance(cache, list):
            for layer_cache in cache:
                if hasattr(layer_cache, "keys"):
                    layer_cache.keys = None
                if hasattr(layer_cache, "values"):
                    layer_cache.values = None
                if hasattr(layer_cache, "offset"):
                    layer_cache.offset = 0

    def get_memory_stats(self) -> MemorySnapshot:
        return capture_memory_snapshot(synchronize=True)

    def get_kv_cache_stats(self, cache: Any) -> KvCacheStats:
        if not isinstance(cache, list) or not cache:
            return KvCacheStats(
                cache_type="mlx_lm_kv_cache",
                na_reasons={"kv_cache": "No active layer caches"},
            )

        allocated_bytes = 0
        used_bytes = 0
        step_size = int(getattr(cache[0], "step", 256))
        for layer_cache in cache:
            nbytes = int(getattr(layer_cache, "nbytes", 0))
            allocated_bytes += nbytes
            keys = getattr(layer_cache, "keys", None)
            values = getattr(layer_cache, "values", None)
            offset = int(getattr(layer_cache, "offset", 0))
            if keys is not None and values is not None and offset > 0:
                b, h_kv, _cap, d_k = keys.shape
                d_v = values.shape[3]
                used_bytes += (
                    b * h_kv * offset * d_k * _dtype_nbytes(keys.dtype)
                    + b * h_kv * offset * d_v * _dtype_nbytes(values.dtype)
                )

        return KvCacheStats(
            cache_type=f"mlx_lm_kv_cache (step={step_size})",
            allocated_bytes=allocated_bytes,
            used_bytes=used_bytes,
            internal_fragmentation=compute_kv_fragmentation(allocated_bytes, used_bytes),
            memory_amplification=compute_memory_amplification(allocated_bytes, used_bytes),
            allocation_count=None,
            growth_count=None,
            copied_bytes=None,
            na_reasons={
                "allocation_count": "mlx_lm.KVCache does not expose allocation counters",
                "growth_count": (
                    f"mlx_lm.KVCache grows in {step_size}-token increments without a counter"
                ),
                "copied_bytes": "mlx_lm.KVCache does not expose cumulative copied bytes",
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
