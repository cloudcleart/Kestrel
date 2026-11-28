"""Token sampling utilities for autoregressive decoding."""

import copy

import mlx.core as mx


def make_sampler(temp: float, top_p: float | None, top_k: int | None):
    """
    Constructs a token sampler function operating on next-token log-probabilities.

    Args:
        temp: Sampling temperature. A value of 0 selects greedy argmax decoding.
        top_p: Optional nucleus sampling cumulative probability threshold.
        top_k: Optional top-k candidate cutoff.

    Returns:
        Callable mapping a log-probability tensor of shape (..., V) to sampled
        token indices.
    """

    def sample(logprobs: mx.array):
        if temp == 0:
            return mx.argmax(logprobs, axis=-1)
        pass

    return sample
