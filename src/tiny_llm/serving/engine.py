"""Continuous-batching serving engine with streaming, sampling, and cancellation."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from copy import copy
from dataclasses import dataclass
import queue
import threading
from typing import Any

import mlx.core as mx
from mlx_lm.tokenizer_utils import (
    BPEStreamingDetokenizer,
    SPMStreamingDetokenizer,
    TokenizerWrapper,
)

from ..runtime.paged_kv_cache import TinyKvPagedPool
from ..runtime.paged_step import PageCoordinator, uses_unified_pages
from ..runtime.prefix_cache import PrefixCache
from ..runtime.sampler import greedy, make_sampler
from .batch_kv_cache import BatchingKvCache
from .scheduler import DecodeRow, make_scheduler


@dataclass(frozen=True)
class SamplingParams:
    """
    Per-request generation and stopping parameters.

    Attributes:
        max_tokens: Positive upper bound on newly generated tokens.
        temperature: Sampling temperature (``0.0`` selects greedy decoding).
        top_p: Optional nucleus sampling threshold in ``(0, 1]``.
        top_k: Optional positive top-k candidate cutoff.
        stop: Optional tuple of non-empty stop strings that terminate generation.
    """

    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float | None = None
    top_k: int | None = None
    stop: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_tokens, bool)
            or not isinstance(self.max_tokens, int)
            or self.max_tokens <= 0
        ):
            raise ValueError("max_tokens must be a positive integer")
        if isinstance(self.temperature, bool) or self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if self.top_p is not None and (
            isinstance(self.top_p, bool) or not (0.0 < float(self.top_p) <= 1.0)
        ):
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k is not None and (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or self.top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer")
        if not isinstance(self.stop, tuple) or any(
            not isinstance(seq, str) or not seq for seq in self.stop
        ):
            raise ValueError("stop must be a tuple of non-empty strings")


@dataclass(frozen=True)
class GenerationChunk:
    """
    One incremental output delta emitted by ``ServingEngine.step()``.

    Attributes:
        request_id: Unique identifier of the request producing this chunk.
        delta_text: Newly emitted text, or an empty string in token-only mode.
        token_id: Most recently generated token ID, or None on terminal control chunks.
        finish_reason: ``"stop"``, ``"length"``, ``"cancelled"``, or None if active.
        prompt_tokens: Number of prompt tokens encoded for the request.
        completion_tokens: Number of completion tokens emitted so far.
    """

    request_id: str
    delta_text: str
    token_id: int | None
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(frozen=True)
class GenerationResult:
    """
    Aggregated final output for one completed serving request.

    Attributes:
        request_id: Unique identifier of the completed request.
        text: Complete generated text excluding prompt and matched stop sequences.
        finish_reason: Terminal reason (``"stop"``, ``"length"``, or ``"cancelled"``).
        prompt_tokens: Number of prompt tokens encoded for the request.
        completion_tokens: Total completion tokens generated.
    """

    request_id: str
    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int


def _eos_token_ids(tokenizer: Any) -> set[int]:
    """
    Extracts the set of EOS token IDs from a tokenizer object.

    Args:
        tokenizer: Tokenizer exposing ``eos_token_ids`` and/or ``eos_token_id``.

    Returns:
        Set of integer EOS token IDs (possibly empty if none configured).
    """
    ids = getattr(tokenizer, "eos_token_ids", None)
    if ids is not None:
        return {int(token_id) for token_id in ids}
    eos_id = getattr(tokenizer, "eos_token_id", None)
    return {int(eos_id)} if eos_id is not None else set()


def _stop_holdback(text: str, stops: tuple[str, ...]) -> int:
    """Return length of the trailing suffix that could still complete a stop string."""
    holdback = 0
    for seq in stops:
        limit = min(len(text), len(seq) - 1)
        for length in range(limit, holdback, -1):
            if text.endswith(seq[:length]):
                holdback = length
                break
    return holdback


def _find_stop_pos(text: str, stops: tuple[str, ...], start: int = 0) -> int | None:
    """Return the earliest match index among stop strings starting at ``start``."""
    matched: int | None = None
    for seq in stops:
        idx = text.find(seq, start)
        if idx != -1 and (matched is None or idx < matched):
            matched = idx
    return matched


def _build_sampler_transform(
    samplers: Sequence[Callable[[mx.array], mx.array] | None],
    *,
    grouped: bool = False,
) -> tuple[
    list[tuple[int, Callable[[mx.array], mx.array]]],
    bool,
    Callable[[mx.array], mx.array],
]:
    """Build a device-side sampling transform for active rows."""
    active = [(i, fn) for i, fn in enumerate(samplers) if fn is not None]
    all_greedy = grouped and all(fn is greedy for _, fn in active)

    def draw(output: mx.array) -> mx.array:
        logits = output[:, -1, :]
        if all_greedy:
            return greedy(logits)
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return mx.stack(
            [
                fn(logits[i] if grouped and fn is greedy else logprobs[i]).reshape(())
                for i, fn in active
            ]
        )

    return active, all_greedy, draw


def _unpack_sampled_ids(
    ids: mx.array,
    samplers: Sequence[Callable[[mx.array], mx.array] | None],
    active: Sequence[tuple[int, Callable[[mx.array], mx.array]]],
    all_greedy: bool,
) -> list[int]:
    """Convert evaluated device token IDs back to a slot-aligned Python list."""
    results = [0] * len(samplers)
    sampled = ids.tolist()
    if all_greedy:
        return [0 if fn is None else int(sampled[i]) for i, fn in enumerate(samplers)]
    for (i, _), token in zip(active, sampled, strict=True):
        results[i] = int(token)
    return results


def _sample_next_tokens(
    model: Any,
    tokens: mx.array,
    offsets: list[int],
    kv_cache: list[Any],
    samplers: Sequence[Callable[[mx.array], mx.array] | None],
    *,
    grouped: bool = False,
) -> list[int]:
    """
    Runs one forward step and samples one next token ID per active batch row.

    Args:
        model: Model callable accepting ``(tokens, offsets, kv_cache, logits_to_keep=1)``.
        tokens: Input token ID matrix of shape ``(B, L)``.
        offsets: Per-row starting KV-cache offsets of length ``B``.
        kv_cache: Per-layer KV cache list.
        samplers: Per-row sampler callables (None for inactive decode slots).
        grouped: Materialize active predictions together instead of row by row.

    Returns:
        List of length ``B`` containing sampled token IDs (0 for inactive rows).
    """
    active, all_greedy, draw = _build_sampler_transform(samplers, grouped=grouped)
    results = [0] * len(samplers)
    unified = uses_unified_pages(model)

    if unified and active:
        ids = model(tokens, offsets, kv_cache, logits_to_keep=1, output_transform=draw)
    else:
        logits = model(tokens, offsets, kv_cache, logits_to_keep=1)
        if not active:
            return results
        if not grouped:
            logits = logits[:, -1, :]
            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            mx.eval(logprobs)
            for i, fn in active:
                results[i] = int(fn(logprobs[i]).item())
            return results
        ids = draw(logits)

    return _unpack_sampled_ids(ids, samplers, active, all_greedy)


@dataclass(frozen=True)
class _QueuedRequest:
    """Prompt and request-specific options awaiting scheduler admission."""

    request_id: str
    prompt_tokens: list[int]
    params: SamplingParams
    stream_window: int | None
    detokenize: bool


@dataclass
class _InFlightRow:
    """Versioned slot binding recorded when an async decode step is submitted."""

    slot: int
    request: _ActiveRequest
    request_id: str
    request_gen: int
    slot_version: int


@dataclass
class _InFlightDecode:
    """State of one lookahead decode step awaiting GPU completion."""

    step_id: int
    predecessor_id: int | None
    rows: list[_InFlightRow]
    samplers: list[Callable[[mx.array], mx.array] | None]
    active: list[tuple[int, Callable[[mx.array], mx.array]]]
    all_greedy: bool
    grouped: bool
    async_handle: Any | None
    ids: mx.array | None
    logprobs: mx.array | None
    masked_caches: list[BatchingKvCache]
    deferred_releases: list[list[Any]]


class _ActiveRequest:
    """Internal per-request state managed by ``ServingEngine``."""

    def __init__(
        self,
        request_id: str,
        prompt_tokens: list[int],
        model: Any,
        tokenizer: Any,
        detokenizer: Any | None,
        params: SamplingParams,
        max_seq_len: int,
        prefix_cache: PrefixCache | None = None,
        grouped_sampling: bool = False,
        generation: int = 0,
        stream_window: int | None = None,
    ):
        """Initialize the sampling, text output, and KV state for one request.

        Args:
            request_id: Unique engine request identifier.
            prompt_tokens: Encoded prompt IDs.
            model: Model that owns the KV pools.
            tokenizer: Source of EOS IDs.
            detokenizer: Private text stream or None for token-only generation.
            params: Sampling and stopping parameters.
            max_seq_len: Maximum combined prompt and generation length.
            prefix_cache: Optional shared prompt cache.
            grouped_sampling: Whether to sample active rows together.
            generation: Request generation used to reject stale results.
            stream_window: Maximum unacknowledged and reserved tokens.
        """
        self.request_id = request_id
        self.generation = generation
        self.stream_window = stream_window
        self.prompt_tokens = mx.array(prompt_tokens, dtype=mx.int32)
        self.prompt_token_count = len(prompt_tokens)
        self.params = params
        self.max_seq_len = max_seq_len
        self.grouped_sampling = grouped_sampling
        self.eos_ids = _eos_token_ids(tokenizer)
        self.sampler = make_sampler(
            temp=params.temperature,
            top_p=params.top_p,
            top_k=params.top_k,
            compact=not grouped_sampling,
        )
        self.detokenizer = detokenizer
        self.kv_cache = model.create_kv_cache()
        self.prefix_cache = prefix_cache if params.temperature == 0 else None
        self.prompt_ids = prompt_tokens if self.prefix_cache else None
        self.offset = (
            self.prefix_cache.attach(self.kv_cache, prompt_tokens)
            if self.prefix_cache
            else 0
        )
        self.completion_tokens = 0
        self.next_token: int | None = None
        self.is_prefill_done = False
        self.is_done = False
        self.cancelled = False
        self.terminated = False
        self.finish_reason: str | None = None
        self.unacked_tokens = 0
        self.reserved_steps = 0
        self.computed_decode_steps = 0
        self._emitted_chars = 0
        self._max_stop_len = max((len(s) for s in params.stop), default=0)

    def decode_row(self) -> DecodeRow:
        """Snapshot the committed state and outstanding credits for scheduling."""
        return DecodeRow(
            self.offset,
            self.next_token or 0,
            self.completion_tokens,
            self.params.max_tokens,
            self.reserved_steps,
            self.unacked_tokens,
            self.stream_window,
            self.is_done or self.cancelled or self.terminated,
        )

    def _decode_delta(self, token_id: int | None, *, final: bool) -> tuple[str, bool]:
        """Decode visible text and detect stops before charging for a token.

        Args:
            token_id: Generated token, or None to flush without adding a token.
            final: Whether EOS or a length limit ended generation.

        Returns:
            The safe text delta and whether a stop string matched.
        """
        emitted = self._emitted_chars
        search_start = max(0, emitted - self._max_stop_len + 1)
        text = ""
        matched = None
        if token_id is not None:
            self.detokenizer.add_token(token_id)
            text = str(self.detokenizer.text)
            matched = _find_stop_pos(text, self.params.stop, search_start)

        if final and matched is None:
            if hasattr(self.detokenizer, "finalize"):
                self.detokenizer.finalize()
            text = str(self.detokenizer.text)
            matched = _find_stop_pos(text, self.params.stop, search_start)

        if matched is not None:
            return text[emitted:matched], True
        if final:
            return text[emitted:], False

        # Hold back incomplete UTF-8 and suffixes that could start a stop string.
        clean_end = len(text)
        while clean_end > emitted and text[clean_end - 1] == "\ufffd":
            clean_end -= 1
        holdback = _stop_holdback(text[:clean_end], self.params.stop)
        safe_end = max(emitted, clean_end - holdback)
        self._emitted_chars = min(safe_end, len(text))
        return text[emitted:safe_end], False

    def _consume_token(self, token_id: int, *, update_offset: bool) -> GenerationChunk:
        """Apply the same EOS, length, and usage rules in both output modes.

        Args:
            token_id: Sampled output token.
            update_offset: Whether to advance the offset for a decode step.

        Returns:
            The confirmed token and any visible text, or a terminal control chunk.
        """
        if update_offset:
            self.offset += 1

        confirmed: int | None = token_id
        if token_id in self.eos_ids:
            self.finish_reason = "stop"
            confirmed = None
        elif self.offset >= self.max_seq_len:
            self.finish_reason = "length"
            confirmed = None
        elif (
            self.completion_tokens + 1 >= self.params.max_tokens
            or self.offset + 1 >= self.max_seq_len
        ):
            self.finish_reason = "length"

        delta = ""
        if self.detokenizer is not None:
            delta, matched = self._decode_delta(
                confirmed, final=self.finish_reason is not None
            )
            if matched:
                self.finish_reason = "stop"
                confirmed = None

        if confirmed is not None:
            self.completion_tokens += 1
            self.next_token = confirmed
        self.is_done = self.finish_reason is not None
        return GenerationChunk(
            request_id=self.request_id,
            delta_text=delta,
            token_id=confirmed,
            finish_reason=self.finish_reason,
            prompt_tokens=self.prompt_token_count,
            completion_tokens=self.completion_tokens,
        )

    def prefill_chunk(self, model: Any, end: int) -> GenerationChunk | None:
        """Execute the planned slice and commit its offset after materialization.

        Args:
            model: Model running the prefill forward pass.
            end: Exclusive end of the planned prompt slice.

        Returns:
            The first generated chunk only when the prompt is fully cached.
        """
        start = self.offset
        tokens = self.prompt_tokens[None, start:end]
        sampled = _sample_next_tokens(
            model,
            tokens,
            [start],
            self.kv_cache,
            [self.sampler],
            grouped=self.grouped_sampling,
        )[0]
        if not uses_unified_pages(model):
            for cache in self.kv_cache:
                cache.materialize()
        self.offset = end
        if end < self.prompt_token_count:
            return None
        if self.prefix_cache and not self.cancelled:
            self.prefix_cache.publish(self.kv_cache, self.prompt_ids)
            self.prompt_ids = None
        self.is_prefill_done = True
        return self._consume_token(sampled, update_offset=False)

    def release(self) -> None:
        """Releases all layer KV caches owned by this request."""
        for cache in self.kv_cache:
            release = getattr(cache, "release", None)
            if release is not None:
                release()


class ServingEngine:
    """
    Stateful continuous-batching inference engine with streaming and cancellation.

    Manages a FIFO request queue, chunked prefill, fixed decode slots backed by
    ``BatchingKvCache``, and per-request sampling parameters.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        max_batch_size: int = 8,
        max_seq_len: int = 512,
        prefill_step: int = 128,
        model_name: str = "tiny-llm",
        prefix_cache_pages: int = 0,
        page_backend: str = "python",
        scheduler_backend: str = "python",
        grouped_sampling: bool = False,
        prefetch: bool = False,
        stream_window: int | None = None,
    ):
        """
        Initializes a continuous-batching serving engine.

        Args:
            model: Model exposing ``num_hidden_layers``, ``create_kv_cache()``,
                and batched forward ``(tokens, offsets, kv_cache, logits_to_keep=1)``.
            tokenizer: Tokenizer exposing ``encode``, ``detokenizer``, and EOS IDs.
            max_batch_size: Maximum concurrent decode slots.
            max_seq_len: Maximum total sequence length (prompt + completion).
            prefill_step: Maximum prompt tokens processed in one prefill chunk.
            grouped_sampling: Evaluate active sampling rows in one device read.
            prefix_cache_pages: Maximum indexed prompt pages. The pool may grow
                on demand to this budget plus one tail per slot. Zero disables reuse.
            page_backend: Use "python" by default or "rust" with unified
                pages. Rust instances share weights and own fresh KV pools.
            scheduler_backend: Batch and prefill planner, "python" or "rust".
            prefetch: Allow one asynchronously submitted lookahead decode step.
            stream_window: Maximum unacknowledged tokens plus reserved decode
                steps per request (``None`` disables backpressure pausing).
            model_name: Identifier reported by API endpoints (e.g. ``/v1/models``).

        Raises:
            ValueError: If ``max_batch_size``, ``max_seq_len``, ``prefill_step``,
                ``page_backend``, ``scheduler_backend`` or ``stream_window`` are invalid.
            ImportError: If the selected Rust backend is unavailable.
        """
        if max_batch_size <= 0 or max_seq_len <= 0 or prefill_step <= 0:
            raise ValueError(
                "max_batch_size, max_seq_len, and prefill_step must be positive"
            )
        if stream_window is not None and (
            isinstance(stream_window, bool)
            or not isinstance(stream_window, int)
            or stream_window <= 0
        ):
            raise ValueError("stream_window must be a positive integer")
        self.scheduler_backend = scheduler_backend
        self._scheduler = make_scheduler(
            scheduler_backend, max_seq_len, prefill_step, max_batch_size
        )
        if page_backend not in ("python", "rust"):
            raise ValueError("page_backend must be 'python' or 'rust'")
        if page_backend == "rust" and not uses_unified_pages(model):
            raise ValueError("Rust page management requires unified pages")
        if uses_unified_pages(model) and (
            page_backend == "rust" or model.page_coordinator.backend != page_backend
        ):
            # Both cache creation and forward dispatch through the model.
            # Preserve the caller's pools and share only the model weights.
            model = copy(model)
            model.page_pools = [
                TinyKvPagedPool(pool.page_size, max_pages=pool.max_pages)
                for pool in model.page_pools
            ]
            model.page_coordinator = PageCoordinator(
                model.page_pools, backend=page_backend
            )
        self.page_backend = page_backend
        self.prefix_cache = None
        if prefix_cache_pages < 0:
            raise ValueError("prefix_cache_pages must be nonnegative")
        if prefix_cache_pages:
            if not uses_unified_pages(model):
                raise ValueError("Prefix caching requires unified pages")
            if model.page_pools[0].page_size % prefill_step:
                raise ValueError(
                    "prefill_step must divide page_size for prefix caching"
                )
            self.prefix_cache = PrefixCache(
                model.page_coordinator,
                prefix_cache_pages,
                max_batch_size=max_batch_size,
            )
        self.model = model
        self.tokenizer = tokenizer
        self._detokenizer_template = None
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.prefill_step = prefill_step
        self.grouped_sampling = grouped_sampling
        self.prefetch = prefetch
        self.stream_window = stream_window
        self.model_name = model_name

        self._lock = threading.Lock()
        self._state_cond = threading.Condition(self._lock)
        self._next_id = 1
        self._next_generation = 1
        self._next_step_id = 1
        self._last_step_id: int | None = None
        self._pending_prefill: _ActiveRequest | None = None
        self._decode_slots: list[_ActiveRequest | None] = [None] * max_batch_size
        self._slot_versions: list[int] = [0] * max_batch_size
        self._in_flight_decode: _InFlightDecode | None = None
        self._kv_caches = [
            BatchingKvCache(max_active_requests=max_batch_size, max_seq_len=max_seq_len)
            for _ in range(model.num_hidden_layers)
        ]
        self._known_ids: set[str] = set()
        self._subscribers: dict[str, queue.Queue[GenerationChunk | None]] = {}

    def _make_detokenizer(self) -> Any:
        """Create a private stream under the scheduler lock on text admission.

        Returns:
            An independent detokenizer with fresh token, text and byte buffers.
        """
        tokenizer = self.tokenizer
        # Only trust the actual mlx-lm factory property. Mocks and subclasses
        # can pass isinstance checks while returning a shared prototype.
        if (
            getattr(type(tokenizer), "detokenizer", None)
            is TokenizerWrapper.detokenizer
        ):
            # The wrapper property is itself a factory. Only these exact mlx-lm
            # types reset every mutable stream field, including pending UTF-8.
            if self._detokenizer_template is None:
                template = tokenizer.detokenizer
                if type(template) not in (
                    BPEStreamingDetokenizer,
                    SPMStreamingDetokenizer,
                ):
                    return template
                template.tokenmap = tuple(template.tokenmap)
                self._detokenizer_template = template
            stream = copy(self._detokenizer_template)
            stream.reset()
            return stream

        # Custom tokenizers may expose a shared prototype with arbitrary state.
        prototype = tokenizer.detokenizer
        inner = getattr(tokenizer, "_tokenizer", None)
        if inner is not None:
            return prototype.__class__(inner)
        stream = prototype.__class__()
        if hasattr(stream, "reset"):
            stream.reset()
        return stream

    def __enter__(self) -> ServingEngine:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def submit(
        self,
        prompt: str,
        params: SamplingParams | None = None,
        *,
        request_id: str | None = None,
        stream_window: int | None = None,
    ) -> str:
        """
        Validates, tokenizes, and enqueues a new generation request.

        Args:
            prompt: Rendered prompt string to generate from.
            params: Optional per-request sampling parameters (defaults to greedy).
            request_id: Optional caller-supplied unique request identifier.
            stream_window: Optional per-request backpressure window override.

        Returns:
            The assigned unique ``request_id``.

        Raises:
            ValueError: If the prompt encodes to zero tokens, exceeds
                ``max_seq_len``, or ``request_id`` is empty/duplicated.
        """
        return self._enqueue(
            prompt, params, request_id=request_id, stream_window=stream_window
        )

    def submit_tokens(
        self,
        prompt_tokens: Sequence[int],
        params: SamplingParams | None = None,
        *,
        request_id: str | None = None,
        stream_window: int | None = None,
        detokenize: bool = True,
    ) -> str:
        """
        Validates and enqueues pre-tokenized prompt IDs directly.

        Args:
            prompt_tokens: Sequence of encoded prompt token IDs.
            params: Optional per-request sampling parameters (defaults to greedy).
            request_id: Optional caller-supplied unique request identifier.
            stream_window: Optional per-request backpressure window override.
            detokenize: Set to False to emit IDs with empty text deltas. Local
                stop strings always enable text decoding and matching.

        Returns:
            The assigned unique ``request_id``.

        Raises:
            ValueError: If tokens are empty, exceed ``max_seq_len``, or ID is invalid.
        """
        return self._enqueue_tokens(
            list(prompt_tokens),
            params,
            request_id=request_id,
            stream_window=stream_window,
            detokenize=detokenize,
        )

    def _enqueue(
        self,
        prompt: str,
        params: SamplingParams | None = None,
        *,
        request_id: str | None = None,
        subscriber: queue.Queue[GenerationChunk | None] | None = None,
        stream_window: int | None = None,
    ) -> str:
        prompt_tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        return self._enqueue_tokens(
            list(prompt_tokens),
            params,
            request_id=request_id,
            subscriber=subscriber,
            stream_window=stream_window,
        )

    def _enqueue_tokens(
        self,
        prompt_tokens: list[int],
        params: SamplingParams | None = None,
        *,
        request_id: str | None = None,
        subscriber: queue.Queue[GenerationChunk | None] | None = None,
        stream_window: int | None = None,
        detokenize: bool = True,
    ) -> str:
        """Validate and queue a pre-tokenized request.

        Args:
            prompt_tokens: Encoded prompt IDs.
            params: Optional sampling and stopping parameters.
            request_id: Optional caller-supplied unique identifier.
            subscriber: Optional queue for a local stream consumer.
            stream_window: Optional per-request backpressure window.
            detokenize: Whether to emit text when no local stops are configured.

        Returns:
            The assigned request identifier.

        Raises:
            ValueError: If the prompt length, window, or identifier is invalid.
        """
        params = params or SamplingParams()
        if not prompt_tokens:
            raise ValueError("prompt must contain at least one token")
        if len(prompt_tokens) > self.max_seq_len:
            raise ValueError("prompt exceeds max_seq_len")
        effective_window = (
            self.stream_window if stream_window is None else stream_window
        )
        if effective_window is not None and (
            isinstance(effective_window, bool)
            or not isinstance(effective_window, int)
            or effective_window <= 0
        ):
            raise ValueError("stream_window must be a positive integer")

        with self._lock:
            if request_id is None:
                request_id = f"req-{self._next_id}"
                self._next_id += 1
                while request_id in self._known_ids:
                    request_id = f"req-{self._next_id}"
                    self._next_id += 1
            elif not request_id or request_id in self._known_ids:
                raise ValueError(f"invalid or duplicate request_id: {request_id!r}")
            self._scheduler.enqueue(
                request_id,
                _QueuedRequest(
                    request_id,
                    list(prompt_tokens),
                    params,
                    effective_window,
                    detokenize,
                ),
            )
            self._known_ids.add(request_id)
            if subscriber is not None:
                self._subscribers[request_id] = subscriber
            self._state_cond.notify_all()
            return request_id

    def stats(self) -> dict[str, Any]:
        """Return live scheduler occupancy and optional KV page pool counters."""
        with self._lock:
            page_stats = (
                self.model.page_coordinator.page_stats()
                if uses_unified_pages(self.model)
                else None
            )
            return {
                "queued": len(self._scheduler),
                "prefilling": int(self._pending_prefill is not None),
                "decoding": sum(req is not None for req in self._decode_slots),
                "page_stats": page_stats,
            }

    def ack(self, request_id: str, count: int = 1) -> None:
        """
        Acknowledges downstream delivery of ``count`` tokens for backpressure credit.

        Args:
            request_id: Identifier of the request whose chunks were consumed.
            count: Number of delivered tokens to acknowledge.
        """
        if count <= 0:
            raise ValueError("count must be positive")
        with self._lock:
            if (
                self._pending_prefill is not None
                and self._pending_prefill.request_id == request_id
            ):
                self._pending_prefill.unacked_tokens = max(
                    0, self._pending_prefill.unacked_tokens - count
                )
                self._state_cond.notify_all()
                return
            for slot, req in enumerate(self._decode_slots):
                if req is not None and req.request_id == request_id:
                    req.unacked_tokens = max(0, req.unacked_tokens - count)
                    self._scheduler.ack_slot(slot, count)
                    self._state_cond.notify_all()
                    return

    def _invalidate_in_flight_request(self, req: _ActiveRequest) -> bool:
        """Mark an active request invalid in any in-flight decode step.

        Returns True when the request was part of the in-flight step and
        requires deferred release on non-unified models.
        """
        inflight = self._in_flight_decode
        if inflight is None:
            return False
        matched = any(row.request is req for row in inflight.rows)
        if not matched:
            return False
        if inflight.async_handle is not None:
            inflight.async_handle.mark_invalid(req.kv_cache[0]._request)
        return True

    def cancel(self, request_id: str) -> bool:
        """
        Cancels a queued, prefilling, or active request and frees its KV cache.

        Args:
            request_id: Identifier of the request to cancel.

        Returns:
            True if the request was found and cancelled, False otherwise.
        """
        with self._lock:
            cancelled = self._scheduler.cancel(request_id)

            if (
                not cancelled
                and self._pending_prefill is not None
                and self._pending_prefill.request_id == request_id
            ):
                req = self._pending_prefill
                req.cancelled = True
                req.terminated = True
                req.finish_reason = "cancelled"
                req.release()
                self._pending_prefill = None
                cancelled = True

            if not cancelled:
                for slot, req in enumerate(self._decode_slots):
                    if req is not None and req.request_id == request_id:
                        req.cancelled = True
                        req.terminated = True
                        req.finish_reason = "cancelled"
                        self._decode_slots[slot] = None
                        self._scheduler.release_slot(slot)
                        self._slot_versions[slot] += 1
                        in_flight = self._invalidate_in_flight_request(req)
                        if (
                            in_flight
                            and self._in_flight_decode is not None
                            and self._in_flight_decode.async_handle is None
                        ):
                            for layer_cache in self._kv_caches:
                                layer_cache.kv_caches[slot] = None
                            self._in_flight_decode.deferred_releases.append(
                                req.kv_cache
                            )
                        else:
                            for layer_cache in self._kv_caches:
                                layer_cache.remove_request(slot)
                        cancelled = True
                        break

            if cancelled:
                self._known_ids.discard(request_id)
                sub = self._subscribers.get(request_id)
                if sub is not None:
                    sub.put(None)
                self._state_cond.notify_all()
            return cancelled

    def has_pending_work(self) -> bool:
        """
        Returns True if any request is queued, prefilling, decoding, or in flight.

        Returns:
            Boolean indicating whether ``step()`` still has work to advance.
        """
        with self._lock:
            return (
                bool(self._scheduler)
                or self._pending_prefill is not None
                or self._in_flight_decode is not None
                or any(req is not None for req in self._decode_slots)
            )

    def _has_runnable_work_locked(self) -> bool:
        if self._in_flight_decode is not None:
            return True
        if self._pending_prefill is None and self._scheduler:
            return True
        if self._pending_prefill is not None:
            if not self._pending_prefill.is_prefill_done:
                return True
            if self._pending_prefill.is_done or None in self._decode_slots:
                return True
        return self._scheduler.has_runnable_decode()

    def _plan_decode_locked(self) -> tuple[list[int], list[int], list[int]]:
        """Plan directly from scheduler-owned slot state without per-step marshaling."""
        return self._scheduler.plan_decode_slots()

    def has_runnable_work(self) -> bool:
        """Returns True if at least one request can make forward progress right now."""
        with self._lock:
            return self._has_runnable_work_locked()

    def _masked_kv_caches(self, runnable_slots: set[int]) -> list[BatchingKvCache]:
        """Return per-layer BatchingKvCache views containing only runnable slots."""
        masked: list[BatchingKvCache] = []
        for layer_cache in self._kv_caches:
            view = BatchingKvCache(
                max_active_requests=self.max_batch_size,
                max_seq_len=self.max_seq_len,
            )
            view.HD = layer_cache.HD
            view.kv_caches = [
                cache if slot in runnable_slots else None
                for slot, cache in enumerate(layer_cache.kv_caches)
            ]
            masked.append(view)
        return masked

    def _promote_pending_prefill_locked(self) -> None:
        req = self._pending_prefill
        if req is None or not req.is_prefill_done:
            return
        if req.is_done or req.cancelled:
            req.terminated = True
            req.release()
            self._known_ids.discard(req.request_id)
            self._pending_prefill = None
        else:
            slot = self._scheduler.admit_slot(
                req.offset,
                req.next_token or 0,
                req.completion_tokens,
                req.params.max_tokens,
                req.reserved_steps,
                req.unacked_tokens,
                req.stream_window,
                req.is_done or req.cancelled or req.terminated,
            )
            if slot is None:
                return
            try:
                for layer_cache, req_cache in zip(self._kv_caches, req.kv_cache):
                    layer_cache.add_request(req_cache, slot)
            except BaseException:
                self._scheduler.release_slot(slot)
                raise
            self._decode_slots[slot] = req
            self._slot_versions[slot] += 1
            self._pending_prefill = None

    def _submit_decode_locked(
        self,
        runnable: list[tuple[int, _ActiveRequest]],
        next_tokens: list[int],
        offsets: list[int],
        samplers: list[Callable | None],
    ) -> _InFlightDecode:
        """Submit one asynchronous lookahead decode step for runnable slots."""
        step_id = self._next_step_id
        self._next_step_id += 1
        predecessor_id = self._last_step_id
        self._last_step_id = step_id

        runnable_slots = {slot for slot, _ in runnable}
        rows = [
            _InFlightRow(
                slot=slot,
                request=req,
                request_id=req.request_id,
                request_gen=req.generation,
                slot_version=self._slot_versions[slot],
            )
            for slot, req in runnable
        ]
        unified = uses_unified_pages(self.model)
        all_active_runnable = all(
            req is None or slot in runnable_slots
            for slot, req in enumerate(self._decode_slots)
        )
        masked_caches = (
            self._kv_caches
            if unified and all_active_runnable
            else self._masked_kv_caches(runnable_slots)
        )
        token_batch = mx.array(next_tokens, dtype=mx.int32).reshape(-1, 1)
        active, all_greedy, draw = _build_sampler_transform(
            samplers, grouped=self.grouped_sampling
        )

        async_handle = None
        ids = None
        logprobs = None
        if unified:
            async_handle = self.model.page_coordinator.submit_async(
                self.model._forward,
                token_batch,
                offsets,
                masked_caches,
                1,
                draw,
            )
        else:
            logits = self.model(token_batch, offsets, masked_caches, logits_to_keep=1)
            if self.grouped_sampling:
                ids = draw(logits)
                mx.async_eval(ids)
            else:
                last = logits[:, -1, :]
                logprobs = last - mx.logsumexp(last, axis=-1, keepdims=True)
                mx.async_eval(logprobs)

        reserved_slots = []
        for slot, req in runnable:
            req.reserved_steps += 1
            req.computed_decode_steps += 1
            reserved_slots.append(slot)
        self._scheduler.reserve_slots(reserved_slots)

        return _InFlightDecode(
            step_id=step_id,
            predecessor_id=predecessor_id,
            rows=rows,
            samplers=samplers,
            active=active,
            all_greedy=all_greedy,
            grouped=self.grouped_sampling,
            async_handle=async_handle,
            ids=ids,
            logprobs=logprobs,
            masked_caches=masked_caches,
            deferred_releases=[],
        )

    def _complete_in_flight_locked(self) -> list[GenerationChunk]:
        """Drain the in-flight decode step, commit valid rows, and discard stale ones."""
        inflight = self._in_flight_decode
        if inflight is None:
            return []
        self._in_flight_decode = None

        valid_rows: list[_InFlightRow] = []
        valid_unified_requests = set()
        for row in inflight.rows:
            current = self._decode_slots[row.slot]
            still_valid = (
                current is row.request
                and not row.request.cancelled
                and not row.request.terminated
                and row.request.generation == row.request_gen
                and self._slot_versions[row.slot] == row.slot_version
            )
            if still_valid:
                valid_rows.append(row)
                if inflight.async_handle is not None:
                    valid_unified_requests.add(row.request.kv_cache[0]._request)

        try:
            if inflight.async_handle is not None:
                raw_ids = inflight.async_handle.complete(
                    valid_requests=valid_unified_requests
                )
                sampled_ids = _unpack_sampled_ids(
                    raw_ids, inflight.samplers, inflight.active, inflight.all_greedy
                )
            elif inflight.ids is not None:
                mx.eval(inflight.ids)
                sampled_ids = _unpack_sampled_ids(
                    inflight.ids,
                    inflight.samplers,
                    inflight.active,
                    inflight.all_greedy,
                )
            else:
                sampled_ids = [0] * len(inflight.samplers)
                if inflight.logprobs is not None:
                    mx.eval(inflight.logprobs)
                    for i, fn in inflight.active:
                        sampled_ids[i] = int(fn(inflight.logprobs[i]).item())
        finally:
            unreserve = []
            for row in inflight.rows:
                row.request.reserved_steps = max(0, row.request.reserved_steps - 1)
                if (
                    self._decode_slots[row.slot] is row.request
                    and self._slot_versions[row.slot] == row.slot_version
                ):
                    unreserve.append(row.slot)
            if unreserve:
                self._scheduler.unreserve_slots(unreserve)
            if inflight.masked_caches is not self._kv_caches:
                for layer_cache, view in zip(self._kv_caches, inflight.masked_caches):
                    if view.HD is not None:
                        layer_cache.HD = view.HD
            for caches in inflight.deferred_releases:
                for cache in caches:
                    release = getattr(cache, "release", None)
                    if release is not None:
                        release()

        emitted: list[GenerationChunk] = []
        for row in valid_rows:
            req = row.request
            chunk = req._consume_token(sampled_ids[row.slot], update_offset=True)
            emitted.append(chunk)
            if req.is_done:
                req.terminated = True
                for layer_cache in self._kv_caches:
                    layer_cache.remove_request(row.slot)
                self._decode_slots[row.slot] = None
                self._scheduler.release_slot(row.slot)
                self._slot_versions[row.slot] += 1
                self._known_ids.discard(req.request_id)
            else:
                if req.stream_window is not None:
                    req.unacked_tokens += 1
                self._scheduler.update_slot(
                    row.slot,
                    req.offset,
                    req.next_token or 0,
                    req.completion_tokens,
                    req.unacked_tokens,
                    False,
                )
        return emitted

    def step(self) -> list[GenerationChunk]:
        """
        Advances the continuous-batching scheduler by one prefill + decode tick.

        Returns:
            List of incremental ``GenerationChunk`` objects produced during this tick.
        """
        emitted: list[GenerationChunk] = []
        with self._lock:
            # 0. When all in-flight decode rows are still valid, drain them first
            #    so decode tokens are not delayed behind a prefill chunk and
            #    staged KV buffer handles are released before any pool growth.
            if self._in_flight_decode is not None and not any(
                row.request.cancelled or row.request.terminated
                for row in self._in_flight_decode.rows
            ):
                emitted.extend(self._complete_in_flight_locked())
                self._promote_pending_prefill_locked()

            # 1. Admit the next queued request if no prefill is currently in flight.
            queued = self._scheduler.admit(self._pending_prefill is not None)
            if queued is not None:
                gen = self._next_generation
                self._next_generation += 1
                self._pending_prefill = _ActiveRequest(
                    request_id=queued.request_id,
                    prompt_tokens=queued.prompt_tokens,
                    model=self.model,
                    tokenizer=self.tokenizer,
                    params=queued.params,
                    max_seq_len=self.max_seq_len,
                    prefix_cache=self.prefix_cache,
                    grouped_sampling=self.grouped_sampling,
                    generation=gen,
                    stream_window=queued.stream_window,
                    detokenizer=(
                        self._make_detokenizer()
                        if queued.detokenize or queued.params.stop
                        else None
                    ),
                )

            # 2. Advance chunked prefill by one chunk and move completed prefills into a decode slot.
            if self._pending_prefill is not None:
                req = self._pending_prefill
                if not req.is_prefill_done:
                    end = self._scheduler.chunk_end(req.offset, req.prompt_token_count)
                    chunk = req.prefill_chunk(self.model, end)
                    if chunk is not None:
                        emitted.append(chunk)
                        if not req.is_done and req.stream_window is not None:
                            req.unacked_tokens += 1
                self._promote_pending_prefill_locked()

            # 3. Complete any previously submitted lookahead decode step before issuing the next.
            if self._in_flight_decode is not None:
                emitted.extend(self._complete_in_flight_locked())
                self._promote_pending_prefill_locked()

            # 4. Run or submit one batched decode step across all runnable decode slots.
            slots, next_tokens, offsets = self._plan_decode_locked()
            if slots:
                runnable = [(slot, self._decode_slots[slot]) for slot in slots]
                samplers = [None] * self.max_batch_size
                for slot, req in runnable:
                    samplers[slot] = req.sampler
                if self.prefetch:
                    self._in_flight_decode = self._submit_decode_locked(
                        runnable, next_tokens, offsets, samplers
                    )
                else:
                    runnable_slots = set(slots)
                    all_active_runnable = all(
                        req is None or slot in runnable_slots
                        for slot, req in enumerate(self._decode_slots)
                    )
                    kv_target = (
                        self._kv_caches
                        if all_active_runnable
                        else self._masked_kv_caches(runnable_slots)
                    )
                    token_batch = mx.array(next_tokens, dtype=mx.int32).reshape(-1, 1)
                    sampled_ids = _sample_next_tokens(
                        self.model,
                        token_batch,
                        offsets,
                        kv_target,
                        samplers,
                        grouped=self.grouped_sampling,
                    )
                    if kv_target is not self._kv_caches:
                        for layer_cache, view in zip(self._kv_caches, kv_target):
                            if view.HD is not None:
                                layer_cache.HD = view.HD
                    for slot, req in runnable:
                        req.computed_decode_steps += 1
                        chunk = req._consume_token(
                            sampled_ids[slot], update_offset=True
                        )
                        emitted.append(chunk)
                        if req.is_done:
                            req.terminated = True
                            for layer_cache in self._kv_caches:
                                layer_cache.remove_request(slot)
                            self._decode_slots[slot] = None
                            self._scheduler.release_slot(slot)
                            self._slot_versions[slot] += 1
                            self._known_ids.discard(req.request_id)
                        else:
                            if req.stream_window is not None:
                                req.unacked_tokens += 1
                            self._scheduler.update_slot(
                                slot,
                                req.offset,
                                req.next_token or 0,
                                req.completion_tokens,
                                req.unacked_tokens,
                                False,
                            )
                    self._promote_pending_prefill_locked()

            for chunk in emitted:
                sub = self._subscribers.get(chunk.request_id)
                if sub is not None:
                    sub.put(chunk)
            if emitted:
                self._state_cond.notify_all()

        return emitted

    def stream(
        self,
        prompt: str,
        params: SamplingParams | None = None,
        *,
        request_id: str | None = None,
    ) -> Iterator[GenerationChunk]:
        """
        Submits a prompt and yields incremental ``GenerationChunk`` updates until done.

        Thread-safe: concurrent ``stream()`` calls on the same engine share
        batched decode steps via per-request subscriber queues without dropping
        chunks belonging to peer requests.

        Args:
            prompt: Rendered prompt string.
            params: Optional per-request sampling parameters.
            request_id: Optional caller-supplied unique request ID.

        Yields:
            ``GenerationChunk`` objects for this request in generation order.
        """
        sub_queue: queue.Queue[GenerationChunk | None] = queue.Queue()
        req_id = self._enqueue(
            prompt, params, request_id=request_id, subscriber=sub_queue
        )
        try:
            finished = False
            while not finished:
                # Drain any chunks already produced (possibly by a peer thread's step).
                got_any = False
                while True:
                    try:
                        item = sub_queue.get_nowait()
                    except queue.Empty:
                        break
                    got_any = True
                    if item is None:
                        finished = True
                        break
                    yield item
                    if item.finish_reason is not None:
                        finished = True
                        break
                    if self.stream_window is not None:
                        self.ack(req_id)
                if finished:
                    break
                if not got_any:
                    if self.has_runnable_work():
                        self.step()
                    elif self.has_pending_work():
                        with self._lock:
                            if (
                                sub_queue.empty()
                                and not self._has_runnable_work_locked()
                            ):
                                self._state_cond.wait(timeout=0.01)
                    elif sub_queue.empty():
                        # A peer thread holding _lock always enqueues chunks before
                        # clearing pending work, so an empty queue here means done.
                        break
        finally:
            self.cancel(req_id)
            with self._lock:
                self._subscribers.pop(req_id, None)

    def generate(
        self,
        prompt: str,
        params: SamplingParams | None = None,
        *,
        request_id: str | None = None,
    ) -> GenerationResult:
        """
        Runs a single prompt to completion and returns the aggregated result.

        Args:
            prompt: Rendered prompt string.
            params: Optional per-request sampling parameters.
            request_id: Optional caller-supplied unique request ID.

        Returns:
            ``GenerationResult`` containing full text, finish reason, and token counts.
        """
        parts: list[str] = []
        last_chunk: GenerationChunk | None = None
        for chunk in self.stream(prompt, params, request_id=request_id):
            if chunk.delta_text:
                parts.append(chunk.delta_text)
            last_chunk = chunk
        assert last_chunk is not None
        return GenerationResult(
            request_id=last_chunk.request_id,
            text="".join(parts),
            finish_reason=last_chunk.finish_reason or "stop",
            prompt_tokens=last_chunk.prompt_tokens,
            completion_tokens=last_chunk.completion_tokens,
        )

    def render_chat_prompt(
        self,
        messages: Sequence[dict[str, str]],
        *,
        enable_thinking: bool = False,
    ) -> str:
        """
        Renders chat messages into a prompt string using the tokenizer's chat template.

        Args:
            messages: Conversation turns formatted as ``{"role", "content"}`` dicts.
            enable_thinking: Whether to enable model thinking tokens.

        Returns:
            Formatted prompt string ready for ``submit`` / ``stream`` / ``generate``.
        """
        return self.tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    def stream_chat(
        self,
        messages: Sequence[dict[str, str]],
        params: SamplingParams | None = None,
        *,
        enable_thinking: bool = False,
        request_id: str | None = None,
    ) -> Iterator[GenerationChunk]:
        """
        Applies the chat template and streams incremental chunks for one conversation.

        Args:
            messages: Conversation turns formatted as ``{"role", "content"}`` dicts.
            params: Optional per-request sampling parameters.
            enable_thinking: Whether to enable model thinking tokens.
            request_id: Optional caller-supplied unique request ID.

        Yields:
            ``GenerationChunk`` objects for this chat completion.
        """
        prompt = self.render_chat_prompt(messages, enable_thinking=enable_thinking)
        yield from self.stream(prompt, params, request_id=request_id)

    def generate_chat(
        self,
        messages: Sequence[dict[str, str]],
        params: SamplingParams | None = None,
        *,
        enable_thinking: bool = False,
        request_id: str | None = None,
    ) -> GenerationResult:
        """
        Applies the chat template and returns the completed chat generation result.

        Args:
            messages: Conversation turns formatted as ``{"role", "content"}`` dicts.
            params: Optional per-request sampling parameters.
            enable_thinking: Whether to enable model thinking tokens.
            request_id: Optional caller-supplied unique request ID.

        Returns:
            ``GenerationResult`` for the conversation turn.
        """
        prompt = self.render_chat_prompt(messages, enable_thinking=enable_thinking)
        return self.generate(prompt, params, request_id=request_id)

    def close(self) -> None:
        """
        Cancels queued and active requests, drains GPU work, and frees all KV caches.
        """
        with self._lock:
            self._scheduler.clear()
            self._scheduler.clear_slots()
            self._detokenizer_template = None
            if self._pending_prefill is not None:
                self._pending_prefill.cancelled = True
                self._pending_prefill.terminated = True
                self._pending_prefill.release()
                self._pending_prefill = None
            for slot, req in enumerate(self._decode_slots):
                if req is not None:
                    req.cancelled = True
                    req.terminated = True
                    self._decode_slots[slot] = None
                    self._slot_versions[slot] += 1
                    in_flight = self._invalidate_in_flight_request(req)
                    if (
                        in_flight
                        and self._in_flight_decode is not None
                        and self._in_flight_decode.async_handle is None
                    ):
                        for layer_cache in self._kv_caches:
                            layer_cache.kv_caches[slot] = None
                        self._in_flight_decode.deferred_releases.append(req.kv_cache)
                    else:
                        for layer_cache in self._kv_caches:
                            layer_cache.remove_request(slot)
                else:
                    for layer_cache in self._kv_caches:
                        layer_cache.remove_request(slot)
            if self._in_flight_decode is not None:
                self._complete_in_flight_locked()
            if self.prefix_cache:
                self.prefix_cache.clear()
            self._known_ids.clear()
            for sub in self._subscribers.values():
                sub.put(None)
            self._subscribers.clear()
            self._state_cond.notify_all()
