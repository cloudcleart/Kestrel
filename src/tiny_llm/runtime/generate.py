from collections.abc import Callable, Generator, Sequence
from contextlib import closing
from typing import Any, NamedTuple

import mlx.core as mx
from mlx_lm.tokenizer_utils import TokenizerWrapper

from ..models.qwen3 import (
    Qwen3FusedModel,
    Qwen3PagedModel,
    Qwen3ReferenceModel,
)
from .paged_kv_cache import TinyKvPagedCache
from .paged_step import uses_unified_pages
from .sampler import greedy


def _last_greedy(logits: mx.array) -> mx.array:
    """Select the final position on device while preserving the batch axis."""
    return greedy(logits[:, -1, :])


def _plan_paged_prefill(caches: Sequence[Any], positions: int | None) -> None:
    """Pass the request's maximum cached length to its paged layers.

    Args:
        caches: Request-local cache handles, one per layer.
        positions: Prompt plus consumed output tokens, or None if unbounded.
    """
    for layer in caches:
        if isinstance(layer, TinyKvPagedCache):
            layer.prefill_token_budget = positions


def _release_kv_cache(kv_cache: Sequence[Any] | None) -> None:
    """
    Releases every layer's request cache, including any owned physical pages.

    Args:
        kv_cache: Sequence of per-layer cache objects exposing an optional
            ``release()`` method, or None.
    """
    if kv_cache is None:
        return
    for layer in kv_cache:
        release = getattr(layer, "release", None)
        if release is not None:
            release()


def generate_tokens(
    model: Any,
    prompt_tokens: Sequence[int],
    cache_factory: Callable[[], Sequence[Any]],
    max_tokens: int,
    eos_token_id: int | None = None,
) -> list[int]:
    """
    Greedily decodes up to ``max_tokens`` token IDs using a fresh request KV cache.

    Does not print or perform chat-template formatting, making it suitable for
    programmatic callers such as the agent harness.

    Args:
        model: Callable accepting ``(tokens, offset, caches)`` and returning
            logits of shape ``(1, L, V)``.
        prompt_tokens: Encoded prompt token IDs to prefill on step 0.
        cache_factory: Zero-argument callable creating one fresh per-layer KV
            cache sequence for this request.
        max_tokens: Positive upper bound on the number of newly generated tokens.
        eos_token_id: Optional stop token ID; generation halts immediately when
            predicted and does not include it in the returned list.

    Returns:
        List of generated token IDs excluding prompt tokens and ``eos_token_id``.

    Raises:
        ValueError: If ``max_tokens`` is not positive.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")

    tokens = mx.array([list(prompt_tokens)])
    caches = list(cache_factory())
    output: list[int] = []
    offset = 0
    try:
        _plan_paged_prefill(caches, tokens.size + max_tokens - 1)
        unified = uses_unified_pages(model)
        for _ in range(max_tokens):
            if unified:
                ids = model(
                    tokens,
                    offset,
                    caches,
                    logits_to_keep=1,
                    output_transform=_last_greedy,
                )
            else:
                logits = model(tokens, offset, caches)
                ids = mx.argmax(logits[:, -1, :], axis=-1)
            token = int(ids.item())
            if eos_token_id is not None and token == eos_token_id:
                break
            output.append(token)
            offset += int(tokens.size)
            tokens = mx.array([[token]])
        return output
    finally:
        _release_kv_cache(caches)


def simple_generate(
    model: Qwen3ReferenceModel,
    tokenizer: TokenizerWrapper,
    prompt: str,
    sampler: Callable[[mx.array], mx.array] | None,
) -> None:
    def _step(model, y):
        pass


def stream_tokens(
    model: Qwen3FusedModel | Qwen3PagedModel,
    prompt_tokens: mx.array,
    *,
    max_tokens: int | None = None,
    eos_token_ids: set[int],
    sampler: Callable[[mx.array], mx.array] | None = None,
    cache: Sequence[Any] | None = None,
    prefetch: bool = False,
) -> Generator[int, None, None]:
    """Yield predictions from a single request, excluding EOS.

    Args:
        model: Offset-aware model with per-layer KV caches.
        prompt_tokens: One-dimensional encoded prompt.
        max_tokens: Optional positive output limit.
        eos_token_ids: Stop tokens, or an empty set for fixed-length decoding.
        sampler: Optional sampler receiving batched log probabilities.
        cache: Empty caller-owned cache, exclusively borrowed until exhaustion
            or close. Otherwise the iterator owns and releases the cache.
        prefetch: Allow one pending greedy prediction. Custom samplers run
            synchronously so unused predictions never consume random state.

    Yields:
        One materialized token ID at a time.

    Raises:
        ValueError: If the prompt, output limit or sampler shape is invalid.
    """
    if prompt_tokens.ndim != 1 or not prompt_tokens.size:
        raise ValueError("expected a nonempty one-dimensional prompt")
    if max_tokens is not None and max_tokens <= 0:
        raise ValueError("max_tokens must be positive")

    kv_cache = model.create_kv_cache() if cache is None else cache
    is_greedy = sampler is None or sampler is greedy

    unified = uses_unified_pages(model)

    def sample_last(logits: mx.array) -> mx.array:
        """Preserve the log-probability contract for custom samplers."""
        logits = logits[:, -1, :]
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        token = sampler(logprobs)
        if token.size != 1:
            raise ValueError(
                "simple generation expects the sampler to return one token"
            )
        return token.reshape(-1).astype(mx.int32)

    transform = _last_greedy if is_greedy else sample_last

    def predict(tokens: mx.array, offset: int) -> mx.array:
        """Append inputs and select a token before the coordinated KV barrier."""
        if unified:
            return model(
                tokens[None],
                offset,
                kv_cache,
                logits_to_keep=1,
                output_transform=transform,
            )
        return transform(model(tokens[None], offset, kv_cache, logits_to_keep=1))

    # Borrowed caches must be able to discard an unconsumed suffix on close.
    ahead = (
        prefetch
        and is_greedy
        and (
            cache is None
            or all(
                isinstance(getattr(layer, "offset", None), int)
                and callable(getattr(layer, "rewind", None))
                for layer in kv_cache
            )
        )
    )
    committed = 0
    offset = prompt_tokens.size
    pending = None
    stream = mx.default_stream(mx.default_device()) if ahead else None
    try:
        # The final prediction is emitted without another model invocation.
        _plan_paged_prefill(
            kv_cache, None if max_tokens is None else offset + max_tokens - 1
        )
        current = predict(prompt_tokens, 0)
        if ahead and not unified:
            mx.async_eval(current)
        emitted = 0
        while True:
            last = max_tokens is not None and emitted + 1 == max_tokens
            if ahead and not last:
                # The caller may resume or close from another stream context.
                stream = mx.default_stream(mx.default_device())
                pending = predict(current, offset)
                if not unified:
                    mx.async_eval(pending)

            token_id = int(current.item())
            committed = offset
            if token_id in eos_token_ids:
                return
            emitted += 1
            yield token_id
            if last:
                return
            current = pending if ahead else predict(current, offset)
            pending = None
            offset += 1
    finally:
        # The page update kernel aliases storage. Drain abandoned work before
        # releasing or rewinding any page, including partially built steps.
        if ahead and (pending is not None or committed != offset):
            mx.synchronize(stream)
        if cache is None:
            _release_kv_cache(kv_cache)
        elif ahead:
            for layer in kv_cache:
                if layer.offset > committed:
                    layer.rewind(layer.offset - committed)


def simple_generate_with_kv_cache(
    model: Qwen3FusedModel | Qwen3PagedModel,
    tokenizer: TokenizerWrapper,
    prompt: str,
    sampler: Callable[[mx.array], mx.array] | None = None,
    *,
    prefetch: bool = False,
    max_tokens: int | None = None,
) -> str:
    """
    Generate text while reusing one request-scoped KV cache.

    Args:
        model: Qwen3 model that accepts an offset and layer caches.
        tokenizer: Tokenizer and incremental detokenizer used for generation.
        prompt: Input text to prefill into the KV cache.
        sampler: Optional token sampler. None uses greedy decoding.
        prefetch: Submit one extra greedy step before reading the current token.
        max_tokens: Optional output limit used to size paged KV storage.

    Returns:
        The generated text, excluding the input prompt.
    """

    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
    if not prompt_tokens:
        raise ValueError("prompt must encode to at least one token")

    tokens = mx.array(prompt_tokens, dtype=mx.int32)
    detokenizer = tokenizer.detokenizer
    detokenizer.reset()
    eos_token_ids = getattr(tokenizer, "eos_token_ids", None)
    if eos_token_ids is None:
        eos_token_ids = {tokenizer.eos_token_id}
    eos_token_ids = {int(token_id) for token_id in eos_token_ids}

    with closing(
        stream_tokens(
            model,
            tokens,
            eos_token_ids=eos_token_ids,
            sampler=sampler,
            prefetch=prefetch,
            max_tokens=max_tokens,
        )
    ) as predictions:
        for token_id in predictions:
            detokenizer.add_token(token_id)
            print(detokenizer.last_segment, end="", flush=True)

    finalize = getattr(detokenizer, "finalize", None)
    if callable(finalize):
        finalize()
    return detokenizer.text


def _greedy_step(model, tokens, offset, kv_cache):
    """Cache all input positions and return one uncached greedy prediction.

    tokens is a one-dimensional sequence; tokens[None] adds the batch axis.
    The returned offset counts consumed inputs, not the predicted token.
    """
    if uses_unified_pages(model):
        token = model(
            tokens[None],
            offset,
            kv_cache,
            logits_to_keep=1,
            output_transform=_last_greedy,
        )
    else:
        token = _last_greedy(model(tokens[None], offset, kv_cache, logits_to_keep=1))
        mx.eval(token)
    return token, offset + tokens.size


def _bounded_draft(model, token, offset, kv_cache, proposal_length, eos_ids):
    """Propose at most proposal_length tokens after an accepted token.

    The returned offset counts cached inputs; the final predicted token has
    not yet entered the cache. EOS is included so the target can verify it.
    """
    proposal = []
    # For x -> a -> b -> c, the proposal is [a, b, c], while the newly
    # cached inputs are [x, a, b]. The caller must account for this one-token gap.
    for _ in range(proposal_length):
        token, offset = _greedy_step(model, token, offset, kv_cache)
        token_id = int(token.item())
        proposal.append(token_id)
        # A draft EOS only ends the proposal; the target can still reject it.
        if token_id in eos_ids:
            break
    return mx.array(proposal, dtype=mx.int32), offset


class _DraftVerification(NamedTuple):
    """Verification results before cache reconciliation or output truncation."""

    # Number of consecutive matches, potentially including a matched EOS.
    matched_count: int
    # Shape [1]: correction on rejection, or bonus token on full acceptance.
    next_token: mx.array
    # Target cache length after consuming all inputs, even rejected positions.
    offset: int


def _verify_draft(model, token, proposal, offset, kv_cache):
    """Verify a proposal in one target call, without committing either cache.

    Logits at input position i predict proposal[i]; the final position predicts
    the bonus token. Stop at the first mismatch, even if later positions match:
    those predictions were conditioned on a rejected prefix.

    next_token is the target correction on rejection, or the bonus token on
    full acceptance. offset includes *all* verification inputs, including any
    rejected suffix. The caller must reconcile caches before the next iteration
    and stop emission at EOS or the token budget.
    """
    # Cast before concatenation: mixing uint32 and int32 can produce int64,
    # which quantized embedding lookups do not support.
    inputs = mx.concatenate(
        [token.reshape(-1).astype(mx.int32), proposal.reshape(-1).astype(mx.int32)]
    )
    # Input [x, a, b] yields predictions [a', b', bonus]. Request every
    # position, rather than only the final logits used in ordinary decoding.
    if uses_unified_pages(model):
        predictions = model(
            inputs[None],
            offset,
            kv_cache,
            logits_to_keep=inputs.size,
            output_transform=lambda logits: greedy(logits[0]),
        )
    else:
        logits = model(inputs[None], offset, kv_cache, logits_to_keep=inputs.size)
        predictions = greedy(logits[0])
        mx.eval(predictions)
    matched_count = 0
    for proposed, predicted in zip(proposal.tolist(), predictions.tolist()):
        if proposed != predicted:
            break
        matched_count += 1
    return _DraftVerification(
        matched_count,
        # Keeping a one-element array lets the next step reuse this as input.
        predictions[matched_count : matched_count + 1],
        offset + inputs.size,
    )


def speculative_generate(
    draft_model: Qwen3FusedModel | Qwen3PagedModel,
    model: Qwen3FusedModel | Qwen3PagedModel,
    draft_tokenizer: TokenizerWrapper,
    tokenizer: TokenizerWrapper,
    prompt: str,
    proposal_length: int = 4,
    max_tokens: int = 256,
) -> str:
    """Bounded proposals, single-call verification and target-only generation.

    Both caches retain the same confirmed prefix before each proposal.
    No unverified draft token is emitted.

    proposal_length=0 selects ordinary target-only greedy decoding.
    max_tokens limits newly emitted non-EOS tokens, excluding the prompt.
    Returns the generated text without the prompt or EOS token.
    """
    # Validate before creating caches or running either model. Explicitly
    # reject bool because Python otherwise treats it as an integer.
    for name, value in (
        ("proposal_length", proposal_length),
        ("max_tokens", max_tokens),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if max_tokens == 0:
        # A zero budget needs neither tokenization nor model allocation.
        return ""

    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not prompt_ids:
        raise ValueError("prompt must encode to at least one token")

    def eos_ids(tok):
        """Support tokenizers with either one EOS ID or a set of EOS IDs."""
        ids = getattr(tok, "eos_token_ids", None)
        return set(ids) if ids is not None else {tok.eos_token_id}

    target_eos = eos_ids(tokenizer)
    # Equal token IDs must mean the same thing in both models. Matching only
    # this prompt is insufficient, so compare EOS IDs and the full vocabulary.
    if draft_tokenizer.encode(prompt, add_special_tokens=False) != prompt_ids:
        raise ValueError("tokenizers encode the prompt differently")
    if eos_ids(draft_tokenizer) != target_eos:
        raise ValueError("tokenizers have different EOS token ids")
    target_vocab = getattr(tokenizer, "get_vocab", None)
    draft_vocab = getattr(draft_tokenizer, "get_vocab", None)
    if not callable(target_vocab) or not callable(draft_vocab):
        raise ValueError("tokenizers must expose comparable vocabularies")
    if target_vocab() != draft_vocab():
        raise ValueError("tokenizers have different token ids")

    # Use the public detokenizer and reset request-local output state.
    detokenizer = tokenizer.detokenizer
    detokenizer.reset()
    cache = draft_cache = None
    prompt_tokens = mx.array(prompt_ids, dtype=mx.int32)
    try:
        cache = model.create_kv_cache()
        positions = prompt_tokens.size + max_tokens - 1
        # Verification can also consume the last proposed output before stopping.
        verify_last = proposal_length > 0 and max_tokens > 1
        _plan_paged_prefill(cache, positions + int(verify_last))
        # Target prefill establishes the first accepted token. Delay draft
        # allocation so an immediate target EOS incurs no draft-model work.
        token, offset = _greedy_step(model, prompt_tokens, 0, cache)
        emitted = 0
        draft_offset = 0

        def emit(token_id):
            """Stream one confirmed non-EOS token and charge it to the budget."""
            nonlocal emitted
            detokenizer.add_token(token_id)
            print(detokenizer.last_segment, end="", flush=True)
            emitted += 1

        def check_offsets():
            """Check the common-prefix invariant across both models and layers."""
            assert offset == draft_offset
            assert all(layer.offset == offset for layer in cache)
            assert all(layer.offset == draft_offset for layer in draft_cache)

        def rewind_to(caches, current, retained):
            """Trim each layer to a logical length using its cache-specific rewind."""
            assert retained <= current
            if current > retained:
                for layer in caches:
                    layer.rewind(current - retained)
            return retained

        while int(token.item()) not in target_eos and emitted < max_tokens:
            # The pending token is accepted but has not entered either cache.
            emit(int(token.item()))
            if emitted == max_tokens:
                break
            if proposal_length and draft_cache is None:
                draft_cache = draft_model.create_kv_cache()
                _plan_paged_prefill(draft_cache, positions)
                draft_first, draft_offset = _greedy_step(
                    draft_model, prompt_tokens, 0, draft_cache
                )
                if int(draft_first.item()) in target_eos:
                    # An unhelpful draft must not terminate target generation.
                    # Disable speculation and let the target finish on its own.
                    proposal_length = 0
            if not proposal_length:
                token, offset = _greedy_step(model, token, offset, cache)
                continue

            check_offsets()
            # Save the common prefix length before speculative inputs extend it.
            base_offset = offset
            proposal, draft_offset = _bounded_draft(
                draft_model,
                token,
                draft_offset,
                draft_cache,
                min(proposal_length, max_tokens - emitted),
                target_eos,
            )
            verification = _verify_draft(model, token, proposal, offset, cache)
            offset = verification.offset
            accepted = 0
            terminal = False
            # Only emit the verified prefix, stopping before EOS or after the
            # last budgeted token. A matched EOS must never reach detokenizer.
            for token_id in proposal[: verification.matched_count].tolist():
                if token_id in target_eos:
                    terminal = True
                    break
                emit(token_id)
                accepted += 1
                if emitted == max_tokens:
                    terminal = True
                    break
            token = verification.next_token
            terminal = terminal or int(token.item()) in target_eos
            # Retain x plus the accepted proposal prefix. The correction/bonus
            # stays pending for the next iteration rather than being cached now.
            retained = base_offset + 1 + accepted
            # With k proposed tokens and m accepted non-EOS tokens, target
            # normally rewinds k-m positions; draft rewinds k-1-m on rejection.
            if terminal:
                # No catch-up model call is needed on termination. Trim to the
                # common confirmed prefix, then release both caches in finally.
                retained = min(retained, draft_offset)
            elif draft_offset < retained:
                # Full acceptance: the draft has predicted, but not consumed,
                # its final proposal token. Cache it before using the bonus.
                _, draft_offset = _greedy_step(
                    draft_model, proposal[-1:], draft_offset, draft_cache
                )
            offset = rewind_to(cache, offset, retained)
            draft_offset = rewind_to(draft_cache, draft_offset, retained)
            check_offsets()
            if terminal:
                break
        finalize = getattr(detokenizer, "finalize", None)
        if callable(finalize):
            finalize()
        return detokenizer.text
    finally:
        # Also run on model/verification errors so paged requests do not leak pages.
        _release_kv_cache(draft_cache)
        _release_kv_cache(cache)
