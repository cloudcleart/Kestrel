"""Numerical and dispatch boundaries for single-token paged BF16 attention."""

import mlx.core as mx
import pytest

from tiny_llm.kernels.attention import paged_attention


@pytest.mark.parametrize(
    "length", [0, 1, 511, 512, 513, 896, 897, 1024, 2047, 2048, 2049, 4096, 4097]
)
def test_long_decode_matches_strided_reduction(length):
    """Compare shuffled pages with dense FP32 and the unchanged general path."""
    mx.random.seed(42 + length)
    count = (length + 127) // 128
    width = max(count, 8) if length < 2 else count
    q = mx.random.normal((1, 16, 1, 128)).astype(mx.bfloat16)
    shape = (width, 8, 128, 128)
    k, v = [mx.random.normal(shape).astype(mx.bfloat16) for _ in range(2)]
    pages = list(reversed(range(count)))
    table = mx.array([pages + [-1] * (width - count)], mx.int32)
    lengths = mx.array([length], mx.int32)

    def run(keys, values):
        """Use a non-default scale to verify scaling in both schedules."""
        return paged_attention(
            q, keys, values, table, lengths, 128, scale=0.13, mask="causal"
        )

    def shifted(x):
        """Offset by one BF16 element to require scalar loads."""
        return mx.concatenate([mx.zeros((1,), x.dtype), x.flatten()])[1:].reshape(shape)

    out = run(k, v)
    assert mx.array_equal(out, run(shifted(k), v)).item()
    assert mx.array_equal(out, run(k, shifted(v))).item()
    if not length:
        assert mx.array_equal(out, mx.zeros_like(q)).item()
        return

    def dense(x):
        """Restore logical order and discard the unwritten tail."""
        return (
            x[mx.array(pages)]
            .transpose(1, 0, 2, 3)
            .reshape(1, 8, -1, 128)[:, :, :length]
            .astype(mx.float32)
        )

    ref = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32), dense(k), dense(v), scale=0.13
    )
    assert mx.max(mx.abs(out - ref)).item() < 0.01
