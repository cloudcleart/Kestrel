"""Continuous-batching serving engine with streaming, sampling, and cancellation."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
import queue
import threading
from typing import Any

import mlx.core as mx

from ..runtime.paged_step import uses_unified_pages
from ..runtime.prefix_cache import PrefixCache
from ..runtime.sampler import greedy, make_sampler
from .batch_kv_cache import BatchingKvCache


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
        delta_text: Newly emitted UTF-8 text segment since the previous chunk.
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


def _make_detokenizer(tokenizer: Any) -> Any:
    """
    Instantiates a fresh per-request streaming detokenizer.

    Args:
        tokenizer: Tokenizer exposing a ``detokenizer`` attribute.

    Returns:
        Independent detokenizer instance supporting ``add_token`` and ``text``.
    """
    detok = tokenizer.detokenizer
    inner = getattr(tokenizer, "_tokenizer", None)
    if inner is not None:
        return detok.__class__(inner)
    instance = detok.__class__()
    if hasattr(instance, "reset"):
        instance.reset()
    return instance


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
    active = [(i, fn) for i, fn in enumerate(samplers) if fn is not None]
    results = [0] * len(samplers)
    unified = uses_unified_pages(model)
    all_greedy = grouped and all(fn is greedy for _, fn in active)

    def draw(output):
        """Build active draws without reading any token back to the host."""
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

    sampled = ids.tolist()
    if all_greedy:
        return [0 if fn is None else sampled[i] for i, fn in enumerate(samplers)]
    for (i, _), token in zip(active, sampled, strict=True):
        results[i] = int(token)
    return results


class _ActiveRequest:
    """Internal per-request state managed by ``ServingEngine``."""

    def __init__(
        self,
        request_id: str,
        prompt_tokens: list[int],
        model: Any,
        tokenizer: Any,
        params: SamplingParams,
        max_seq_len: int,
        prefill_step: int,
        prefix_cache: PrefixCache | None = None,
        grouped_sampling: bool = False,
    ):
        self.request_id = request_id
        self.prompt_tokens = mx.array(prompt_tokens, dtype=mx.int32)
        self.prompt_token_count = len(prompt_tokens)
        self.params = params
        self.max_seq_len = max_seq_len
        self.prefill_step = prefill_step
        self.grouped_sampling = grouped_sampling
        self.eos_ids = _eos_token_ids(tokenizer)
        self.sampler = make_sampler(
            temp=params.temperature,
            top_p=params.top_p,
            top_k=params.top_k,
            compact=not grouped_sampling,
        )
        self.detokenizer = _make_detokenizer(tokenizer)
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
        self.finish_reason: str | None = None
        self._emitted_text = ""
        self._max_stop_len = max((len(s) for s in params.stop), default=0)

    def _current_text(self, *, final: bool = False) -> str:
        if final and hasattr(self.detokenizer, "finalize"):
            self.detokenizer.finalize()
        return str(self.detokenizer.text)

    def _consume_token(self, token_id: int, *, update_offset: bool) -> GenerationChunk:
        if update_offset:
            self.offset += 1

        if token_id in self.eos_ids:
            self.is_done = True
            self.finish_reason = "stop"
            full_text = self._current_text(final=True)
            delta = full_text[len(self._emitted_text) :]
            self._emitted_text = full_text
            return GenerationChunk(
                request_id=self.request_id,
                delta_text=delta,
                token_id=None,
                finish_reason="stop",
                prompt_tokens=self.prompt_token_count,
                completion_tokens=self.completion_tokens,
            )

        self.completion_tokens += 1
        self.next_token = token_id
        self.detokenizer.add_token(token_id)

        # Check stop sequences against the full decoded text.
        full_text = self._current_text(final=False)
        matched_stop_pos: int | None = None
        for seq in self.params.stop:
            idx = full_text.find(seq)
            if idx != -1 and (matched_stop_pos is None or idx < matched_stop_pos):
                matched_stop_pos = idx

        if matched_stop_pos is not None:
            self.is_done = True
            self.finish_reason = "stop"
            safe_text = full_text[:matched_stop_pos]
            delta = (
                safe_text[len(self._emitted_text) :]
                if len(safe_text) >= len(self._emitted_text)
                else ""
            )
            self._emitted_text = safe_text
            return GenerationChunk(
                request_id=self.request_id,
                delta_text=delta,
                token_id=token_id,
                finish_reason="stop",
                prompt_tokens=self.prompt_token_count,
                completion_tokens=self.completion_tokens,
            )

        reached_limit = (
            self.completion_tokens >= self.params.max_tokens
            or self.offset + 1 >= self.max_seq_len
        )
        if reached_limit:
            self.is_done = True
            self.finish_reason = "length"
            full_text = self._current_text(final=True)
            delta = full_text[len(self._emitted_text) :]
            self._emitted_text = full_text
            return GenerationChunk(
                request_id=self.request_id,
                delta_text=delta,
                token_id=token_id,
                finish_reason="length",
                prompt_tokens=self.prompt_token_count,
                completion_tokens=self.completion_tokens,
            )

        # Hold back up to (max_stop_len - 1) trailing chars so partial stop
        # sequences are never streamed prematurely before matching completes.
        holdback = max(self._max_stop_len - 1, 0)
        safe_end = max(len(self._emitted_text), len(full_text) - holdback)
        delta = full_text[len(self._emitted_text) : safe_end]
        self._emitted_text = full_text[:safe_end]
        return GenerationChunk(
            request_id=self.request_id,
            delta_text=delta,
            token_id=token_id,
            finish_reason=None,
            prompt_tokens=self.prompt_token_count,
            completion_tokens=self.completion_tokens,
        )

    def prefill_chunk(self, model: Any) -> GenerationChunk | None:
        """Processes one chunk of prompt tokens; emits a chunk on the final chunk."""
        start = self.offset
        end = min(start + self.prefill_step, self.prompt_token_count)
        tokens = self.prompt_tokens[None, start:end]
        sampled = _sample_next_tokens(
            model,
            tokens,
            [start],
            self.kv_cache,
            [self.sampler],
            grouped=self.grouped_sampling,
        )[0]
        for cache in self.kv_cache:
            cache.materialize()
        self.offset = end
        if end < self.prompt_token_count:
            return None
        if self.prefix_cache:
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
        grouped_sampling: bool = False,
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
            model_name: Identifier reported by API endpoints (e.g. ``/v1/models``).

        Raises:
            ValueError: If ``max_batch_size``, ``max_seq_len``, or ``prefill_step``
                are not positive integers.
        """
        if max_batch_size <= 0 or max_seq_len <= 0 or prefill_step <= 0:
            raise ValueError(
                "max_batch_size, max_seq_len, and prefill_step must be positive"
            )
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
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.prefill_step = prefill_step
        self.grouped_sampling = grouped_sampling
        self.model_name = model_name

        self._lock = threading.Lock()
        self._next_id = 1
        self._queue: deque[tuple[str, list[int], SamplingParams]] = deque()
        self._pending_prefill: _ActiveRequest | None = None
        self._decode_slots: list[_ActiveRequest | None] = [None] * max_batch_size
        self._kv_caches = [
            BatchingKvCache(max_active_requests=max_batch_size, max_seq_len=max_seq_len)
            for _ in range(model.num_hidden_layers)
        ]
        self._known_ids: set[str] = set()
        self._subscribers: dict[str, queue.Queue[GenerationChunk | None]] = {}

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
    ) -> str:
        """
        Validates, tokenizes, and enqueues a new generation request.

        Args:
            prompt: Rendered prompt string to generate from.
            params: Optional per-request sampling parameters (defaults to greedy).
            request_id: Optional caller-supplied unique request identifier.

        Returns:
            The assigned unique ``request_id``.

        Raises:
            ValueError: If the prompt encodes to zero tokens, exceeds
                ``max_seq_len``, or ``request_id`` is empty/duplicated.
        """
        return self._enqueue(prompt, params, request_id=request_id)

    def _enqueue(
        self,
        prompt: str,
        params: SamplingParams | None = None,
        *,
        request_id: str | None = None,
        subscriber: queue.Queue[GenerationChunk | None] | None = None,
    ) -> str:
        params = params or SamplingParams()
        prompt_tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        if not prompt_tokens:
            raise ValueError("prompt must contain at least one token")
        if len(prompt_tokens) > self.max_seq_len:
            raise ValueError("prompt exceeds max_seq_len")

        with self._lock:
            if request_id is None:
                request_id = f"req-{self._next_id}"
                self._next_id += 1
                while request_id in self._known_ids:
                    request_id = f"req-{self._next_id}"
                    self._next_id += 1
            elif not request_id or request_id in self._known_ids:
                raise ValueError(f"invalid or duplicate request_id: {request_id!r}")
            self._known_ids.add(request_id)
            if subscriber is not None:
                self._subscribers[request_id] = subscriber
            self._queue.append((request_id, list(prompt_tokens), params))
            return request_id

    def cancel(self, request_id: str) -> bool:
        """
        Cancels a queued, prefilling, or active request and frees its KV cache.

        Args:
            request_id: Identifier of the request to cancel.

        Returns:
            True if the request was found and cancelled, False otherwise.
        """
        with self._lock:
            cancelled = False
            for idx, (queued_id, _, _) in enumerate(self._queue):
                if queued_id == request_id:
                    del self._queue[idx]
                    cancelled = True
                    break

            if (
                not cancelled
                and self._pending_prefill is not None
                and self._pending_prefill.request_id == request_id
            ):
                self._pending_prefill.release()
                self._pending_prefill = None
                cancelled = True

            if not cancelled:
                for slot, req in enumerate(self._decode_slots):
                    if req is not None and req.request_id == request_id:
                        for layer_cache in self._kv_caches:
                            layer_cache.remove_request(slot)
                        self._decode_slots[slot] = None
                        cancelled = True
                        break

            if cancelled:
                self._known_ids.discard(request_id)
                sub = self._subscribers.get(request_id)
                if sub is not None:
                    sub.put(None)
            return cancelled

    def has_pending_work(self) -> bool:
        """
        Returns True if any request is queued, prefilling, or actively decoding.

        Returns:
            Boolean indicating whether ``step()`` still has work to advance.
        """
        with self._lock:
            return (
                bool(self._queue)
                or self._pending_prefill is not None
                or any(req is not None for req in self._decode_slots)
            )

    def step(self) -> list[GenerationChunk]:
        """
        Advances the continuous-batching scheduler by one prefill + decode tick.

        Returns:
            List of incremental ``GenerationChunk`` objects produced during this tick.
        """
        emitted: list[GenerationChunk] = []
        with self._lock:
            # 1. Admit the next queued request if no prefill is currently in flight.
            if self._pending_prefill is None and self._queue:
                request_id, prompt_tokens, params = self._queue.popleft()
                self._pending_prefill = _ActiveRequest(
                    request_id=request_id,
                    prompt_tokens=prompt_tokens,
                    model=self.model,
                    tokenizer=self.tokenizer,
                    params=params,
                    max_seq_len=self.max_seq_len,
                    prefill_step=self.prefill_step,
                    prefix_cache=self.prefix_cache,
                    grouped_sampling=self.grouped_sampling,
                )

            # 2. Advance chunked prefill by one chunk and move completed prefills into a decode slot.
            if self._pending_prefill is not None:
                req = self._pending_prefill
                if not req.is_prefill_done:
                    chunk = req.prefill_chunk(self.model)
                    if chunk is not None:
                        emitted.append(chunk)
                if req.is_prefill_done:
                    if req.is_done:
                        req.release()
                        self._known_ids.discard(req.request_id)
                        self._pending_prefill = None
                    elif None in self._decode_slots:
                        slot = self._decode_slots.index(None)
                        for layer_cache, req_cache in zip(
                            self._kv_caches, req.kv_cache
                        ):
                            layer_cache.add_request(req_cache, slot)
                        self._decode_slots[slot] = req
                        self._pending_prefill = None

            # 3. Run one batched decode step across all active decode slots.
            if any(req is not None for req in self._decode_slots):
                next_tokens = [
                    0 if req is None or req.next_token is None else req.next_token
                    for req in self._decode_slots
                ]
                offsets = [
                    0 if req is None else req.offset for req in self._decode_slots
                ]
                samplers = [
                    None if req is None else req.sampler for req in self._decode_slots
                ]
                token_batch = mx.array(next_tokens, dtype=mx.int32).reshape(-1, 1)
                sampled_ids = _sample_next_tokens(
                    self.model,
                    token_batch,
                    offsets,
                    self._kv_caches,
                    samplers,
                    grouped=self.grouped_sampling,
                )
                for slot, req in enumerate(self._decode_slots):
                    if req is None:
                        continue
                    chunk = req._consume_token(sampled_ids[slot], update_offset=True)
                    emitted.append(chunk)
                    if req.is_done:
                        for layer_cache in self._kv_caches:
                            layer_cache.remove_request(slot)
                        self._decode_slots[slot] = None
                        self._known_ids.discard(req.request_id)

            for chunk in emitted:
                sub = self._subscribers.get(chunk.request_id)
                if sub is not None:
                    sub.put(chunk)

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
                if finished:
                    break
                if not got_any:
                    if self.has_pending_work():
                        self.step()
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
        Releases all pending and active KV caches and clears queued requests.
        """
        with self._lock:
            self._queue.clear()
            if self._pending_prefill is not None:
                self._pending_prefill.release()
                self._pending_prefill = None
            for slot in range(self.max_batch_size):
                for layer_cache in self._kv_caches:
                    layer_cache.remove_request(slot)
                self._decode_slots[slot] = None
            if self.prefix_cache:
                self.prefix_cache.clear()
            self._known_ids.clear()
            for sub in self._subscribers.values():
                sub.put(None)
            self._subscribers.clear()
