"""Continuous batching request state and chunked-prefill scheduler."""

from datetime import datetime
from typing import Any

import mlx.core as mx
from mlx_lm.tokenizer_utils import TokenizerWrapper

from ..runtime.paged_step import uses_unified_pages
from .batch_kv_cache import BatchingKvCache
from .scheduler import make_scheduler


def _step(model: Any, y: mx.array, offsets: list[int], kv_cache: list[Any]) -> mx.array:
    """
    Runs one forward pass and returns greedy next-token IDs for each batch row.

    Args:
        model: Model callable accepting (tokens, offsets, kv_cache, logits_to_keep=1).
        y: Input token ID tensor with shape (B, L).
        offsets: Per-row starting KV-cache offsets of length B.
        kv_cache: Per-layer KV cache list (single-request or BatchingKvCache).

    Returns:
        Greedy next-token ID tensor with shape (B,).
    """
    # Each layer cache builds its page table after appending the current K/V.
    # Preserve request slot order without packing variable-length requests into dense K/V.
    if uses_unified_pages(model):
        return model(
            y, offsets, kv_cache, logits_to_keep=1, output_transform=_batch_greedy
        )
    return _batch_greedy(model(y, offsets, kv_cache, logits_to_keep=1))


def _batch_greedy(logits: mx.array) -> mx.array:
    """Keep the batched decoder's normalized-score tie behavior."""
    logits = logits[:, -1, :]
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return mx.argmax(logprobs, axis=-1)


class Request:
    """
    Tracks chunked prefill and autoregressive decode state for one serving request.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: TokenizerWrapper,
        prompt: str,
        prefill_max_step: int = 128,
        prompt_idx: int = 0,
        max_seq_len: int = 512,
        *,
        scheduler=None,
    ):
        if prefill_max_step <= 0:
            raise ValueError("prefill_max_step must be positive")
        self.prompt = prompt
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        if len(tokens) > max_seq_len:
            raise ValueError("prompt exceeds max_seq_len")
        if not tokens:
            raise ValueError("prompt must contain at least one token")
        self.max_seq_len = max_seq_len
        self.kv_cache = model.create_kv_cache()
        self.model = model
        self.detokenizer = tokenizer.detokenizer.__class__(tokenizer._tokenizer)
        self.prefill_tokens = mx.array(tokens, dtype=mx.int32)
        self.prefill_max_step = prefill_max_step
        self._scheduler = (
            make_scheduler("python", max_seq_len, prefill_max_step)
            if scheduler is None
            else scheduler
        )
        self.is_done = False
        self.is_prefill_done = False
        self.eos_token_id = tokenizer.eos_token_id
        self.next_token = None
        self.offset = 0
        self.prompt_idx = prompt_idx

    def try_prefill(self):
        """Process one prompt chunk and emit a token only after the final chunk."""
        if self.is_prefill_done:
            raise ValueError("prefill called after done")
        start = self.offset
        end = self._scheduler.chunk_end(start, self.prefill_tokens.size)
        token = _step(
            self.model, self.prefill_tokens[None, start:end], [start], self.kv_cache
        )
        # Bound MLX's lazy graph before yielding to the next scheduler iteration.
        for cache in self.kv_cache:
            cache.materialize()
        self.offset = end
        if end < self.prefill_tokens.size:
            return
        self.is_prefill_done = True
        self.decode_done(token.item(), update_offset=False)

    def decode_done(self, token, update_offset=True):
        # offset counts cached tokens; the newly predicted token is not cached yet.
        if self.is_done:
            raise ValueError("decode called after done")
        if update_offset:
            self.offset += 1
        if token == self.eos_token_id or self.offset >= self.max_seq_len:
            self.is_done = True
            return
        self.next_token = token
        self.detokenizer.add_token(token)
        # The newly generated token counts toward total length even before it enters the KV cache.
        # Stop at the limit to avoid an extra decode whose prediction would be discarded.
        if self.offset + 1 >= self.max_seq_len:
            self.is_done = True

    def text(self):
        if self.is_done and hasattr(self.detokenizer, "finalize"):
            self.detokenizer.finalize()
        return self.detokenizer.text


def _print_progress(
    requests: list[Request | None],
    pending_prefill_request: Request | None,
    queue_size: int,
    progress_cnt: int,
    start_time: datetime,
):
    print(f"  --- {datetime.now() - start_time}")
    animation_frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    animation_frame = animation_frames[progress_cnt % len(animation_frames)]
    for i, request in enumerate(requests):
        if request is None:
            print(f"  Decode #{i}: idle", flush=True)
        else:
            text_preview = request.text()[-80:].replace("\n", " ")
            print(
                f"{animation_frame} Decode [req {request.prompt_idx}, {request.offset}]: {text_preview}",
                flush=True,
            )
    if pending_prefill_request is not None:
        if pending_prefill_request.is_prefill_done:
            print(
                f"  Prefill [req {pending_prefill_request.prompt_idx}]: done, waiting for slot, {queue_size} requests in queue",
                flush=True,
            )
            return
        percentage = (
            pending_prefill_request.offset / pending_prefill_request.prefill_tokens.size
        ) * 100
        print(
            f"{animation_frame} Prefill [req {pending_prefill_request.prompt_idx}]: {percentage:.2f}% ({pending_prefill_request.prefill_tokens.size - pending_prefill_request.offset} remaining tokens)",
            flush=True,
        )
    else:
        print(f"  Prefill: idle, {queue_size} requests in queue", flush=True)


def batch_generate(
    model: Any,
    tokenizer: TokenizerWrapper,
    prompts: list[str],
    max_seq_len: int = 512,
    batch_size: int = 5,
    prefill_step: int = 128,
    *,
    scheduler_backend: str = "python",
) -> list[tuple[int, str]]:
    """
    Generates completions for multiple prompts using continuous batching and chunked prefill.

    Args:
        model: Model exposing num_hidden_layers, create_kv_cache(), and batched forward.
        tokenizer: Tokenizer and detokenizer wrapper used to encode prompts and decode outputs.
        prompts: Input prompt strings to schedule.
        max_seq_len: Maximum total sequence length (prompt + generated tokens) per request.
        batch_size: Maximum number of concurrently active decode slots.
        prefill_step: Maximum prompt tokens processed per prefill chunk.
        scheduler_backend: Batch and prefill planner, "python" or "rust".

    Returns:
        List of (prompt_index, generated_text) pairs in completion order.

    Raises:
        ValueError: If the backend or generation limits are invalid.
        ImportError: If the requested Rust extension is unavailable.
    """
    if batch_size <= 0 or max_seq_len <= 0:
        raise ValueError("batch_size and max_seq_len must be positive")
    scheduler = make_scheduler(scheduler_backend, max_seq_len, prefill_step, batch_size)
    for idx, prompt in enumerate(prompts):
        scheduler.enqueue(str(idx), (idx, prompt))
    decode_requests: list[Request | None] = [None] * batch_size
    kv_cache = [
        BatchingKvCache(max_active_requests=batch_size, max_seq_len=max_seq_len)
        for _ in range(model.num_hidden_layers)
    ]
    result = []
    pending_prefill_request = None
    progress_cnt = 0
    start_time = datetime.now()

    try:
        while True:
            if (
                not scheduler
                and pending_prefill_request is None
                and not any(decode_requests)
            ):
                break
            queued = scheduler.admit(pending_prefill_request is not None)
            if queued is not None:
                next_request_idx, prompt = queued
                pending_prefill_request = Request(
                    model,
                    tokenizer,
                    prompt,
                    prefill_step,
                    next_request_idx,
                    max_seq_len,
                    scheduler=scheduler,
                )

            # In every iteration, we do a prefill first
            if pending_prefill_request is not None:
                made_progress = False
                if not pending_prefill_request.is_prefill_done:
                    pending_prefill_request.try_prefill()
                    made_progress = True
                if pending_prefill_request.is_prefill_done:
                    request = pending_prefill_request
                    if request.is_done:
                        result.append((request.prompt_idx, request.text()))
                        for cache in request.kv_cache:
                            cache.release()
                        pending_prefill_request = None
                    elif (
                        slot := scheduler.admit_slot(
                            request.offset, request.next_token or 0
                        )
                    ) is not None:
                        try:
                            for cache, request_cache in zip(
                                kv_cache, request.kv_cache
                            ):
                                cache.add_request(request_cache, slot)
                        except BaseException:
                            scheduler.release_slot(slot)
                            raise
                        decode_requests[slot] = request
                        pending_prefill_request = None
                if made_progress:
                    _print_progress(
                        decode_requests,
                        pending_prefill_request,
                        len(scheduler),
                        progress_cnt,
                        start_time,
                    )
                    progress_cnt += 1

            # After the prefill request moves forward one step, we do the decode
            slots, next_tokens, offsets = scheduler.plan_decode_slots()
            if slots:
                next_tokens = mx.array(next_tokens, dtype=mx.int32)
                next_tokens = _step(
                    model, next_tokens.reshape(-1, 1), offsets, kv_cache
                )
                for i in slots:
                    request = decode_requests[i]
                    request.decode_done(next_tokens[i].item())
                    if request.is_done:
                        result.append((request.prompt_idx, request.text()))
                        for cache in kv_cache:
                            cache.remove_request(i)
                        decode_requests[i] = None
                        scheduler.release_slot(i)
                    else:
                        scheduler.update_slot(
                            i, request.offset, request.next_token or 0, 0, 0, False
                        )
                _print_progress(
                    decode_requests,
                    pending_prefill_request,
                    len(scheduler),
                    progress_cnt,
                    start_time,
                )
                progress_cnt += 1
    finally:
        # Release every layer on success or failure; pending prefill may already own pages.
        # remove_request/release are idempotent, so completed requests are not freed twice.
        if pending_prefill_request is not None:
            for cache in pending_prefill_request.kv_cache:
                cache.release()
        for layer_cache in kv_cache:
            for slot in range(batch_size):
                layer_cache.remove_request(slot)
    return result


__all__ = ["Request", "batch_generate"]
