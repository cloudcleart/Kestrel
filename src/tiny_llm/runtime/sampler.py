"""Token sampling utilities for autoregressive decoding."""

from collections.abc import Callable

import mlx.core as mx


def greedy(scores: mx.array) -> mx.array:
    """Return the first maximum token ID in each row."""
    return mx.argmax(scores, axis=-1).astype(mx.int32)


def make_sampler(
    temp: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    *,
    compact: bool = True,
) -> Callable[[mx.array], mx.array]:
    """
    Constructs a token sampler operating on next-token log-probabilities.

    Supports greedy decoding (``temp == 0``) as well as temperature scaling,
    top-k truncation, and nucleus (top-p) sampling for both 1D ``(V,)`` and
    batched 2D ``(B, V)`` log-probability tensors.

    Args:
        temp: Sampling temperature. Must be non-negative; ``0`` selects greedy
            argmax decoding.
        top_p: Optional cumulative probability cutoff in ``(0, 1]`` for nucleus
            sampling (applied only when ``temp > 0``).
        top_k: Optional positive integer limiting sampling to the ``top_k``
            highest-probability tokens (applied only when ``temp > 0``).
        compact: Reduce top-p to k candidates when possible. Disable for
            independently scheduled rows to avoid a host check for ties.

    Returns:
        Callable mapping log-probabilities of shape ``(..., V)`` to sampled
        ``int32`` token indices of shape ``(...,)``.

    Raises:
        ValueError: If ``temp < 0``, ``top_p`` is outside ``(0, 1]``, or
            ``top_k`` is not a positive integer.
    """
    if isinstance(temp, bool) or temp < 0:
        raise ValueError("temp must be non-negative")
    if top_p is not None and (
        isinstance(top_p, bool) or not (0.0 < float(top_p) <= 1.0)
    ):
        raise ValueError("top_p must be in (0, 1]")
    if top_k is not None and (
        isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer")

    if temp == 0:
        return greedy

    def sample(logprobs: mx.array) -> mx.array:
        """Sample the temperature-scaled distribution after truncation."""
        logits = logprobs.astype(mx.float32) / float(temp)
        nucleus = top_p is not None and top_p < 1.0
        candidates = None
        if top_k is not None and top_k < logits.shape[-1]:
            # Partition at k+1 (zero-based index k), leaving k winners before it.
            partition = mx.argpartition(-logits, kth=top_k, axis=-1)
            winners = partition[..., :top_k]
            values = mx.take_along_axis(logits, winners, axis=-1)
            cutoff = mx.min(values, axis=-1, keepdims=True)
            if nucleus and compact:
                runner_up = mx.take_along_axis(
                    logits, partition[..., top_k : top_k + 1], axis=-1
                )
                if not mx.any(runner_up == cutoff).item():
                    # Preserve vocabulary order for ties inside the nucleus.
                    candidates = mx.sort(winners, axis=-1)
            if candidates is None:
                logits = mx.where(logits >= cutoff, logits, -mx.inf)
            else:
                logits = mx.take_along_axis(logits, candidates, axis=-1)

        if not nucleus:
            return mx.random.categorical(logits, axis=-1).astype(mx.int32)

        probs = mx.softmax(logits, axis=-1)
        order = mx.argsort(-probs, axis=-1)
        sorted_probs = mx.take_along_axis(probs, order, axis=-1)
        prior = mx.cumsum(sorted_probs, axis=-1) - sorted_probs
        sorted_logits = mx.take_along_axis(logits, order, axis=-1)
        filtered = mx.where(prior < float(top_p), sorted_logits, -mx.inf)
        draw = mx.random.categorical(filtered, axis=-1)[..., None]
        ids = mx.take_along_axis(order, draw, axis=-1)
        if candidates is not None:
            ids = mx.take_along_axis(candidates, ids, axis=-1)
        return ids[..., 0].astype(mx.int32)

    return sample
