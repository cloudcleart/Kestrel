"""Token sampling utilities for autoregressive decoding."""

from collections.abc import Callable

import mlx.core as mx


def make_sampler(
    temp: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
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
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0):
        raise ValueError("top_k must be a positive integer")

    def sample(logprobs: mx.array) -> mx.array:
        if temp == 0:
            return mx.argmax(logprobs, axis=-1).astype(mx.int32)

        logits = logprobs.astype(mx.float32) / float(temp)
        vocab_size = logits.shape[-1]

        if top_k is not None and top_k < vocab_size:
            # Find the k-th largest value per row and mask strictly smaller entries.
            top_indices = mx.argpartition(-logits, kth=top_k - 1, axis=-1)[..., :top_k]
            top_values = mx.take_along_axis(logits, top_indices, axis=-1)
            threshold = mx.min(top_values, axis=-1, keepdims=True)
            logits = mx.where(logits >= threshold, logits, -mx.inf)

        if top_p is not None and top_p < 1.0:
            # Sort probabilities descending, mask tail beyond cumulative top_p,
            # while always retaining the highest-probability token (index 0).
            probs = mx.softmax(logits, axis=-1)
            sorted_indices = mx.argsort(-probs, axis=-1)
            sorted_probs = mx.take_along_axis(probs, sorted_indices, axis=-1)
            cumulative = mx.cumsum(sorted_probs, axis=-1)
            # Keep token i if the cumulative probability *before* i is < top_p.
            prior_cumulative = cumulative - sorted_probs
            keep_sorted = prior_cumulative < float(top_p)
            sorted_logits = mx.take_along_axis(logits, sorted_indices, axis=-1)
            filtered_sorted = mx.where(keep_sorted, sorted_logits, -mx.inf)
            # Map filtered values back to original vocabulary positions.
            inv_indices = mx.argsort(sorted_indices, axis=-1)
            logits = mx.take_along_axis(filtered_sorted, inv_indices, axis=-1)

        return mx.random.categorical(logits, axis=-1).astype(mx.int32)

    return sample
