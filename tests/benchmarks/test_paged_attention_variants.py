"""Check the independent Metal schedule comparisons on padded batches."""

import mlx.core as mx
import pytest

from benchmarks.paged_attention_variants import candidate, fixture


@pytest.mark.parametrize("ratio", [1, 2, 4])
def test_partitioned_attention_skips_empty_pages_and_rows(ratio):
    """Keep shuffled, ragged requests separate when partitions outnumber pages."""
    mx.random.seed(42)
    inputs, reference, _ = fixture([513, 0, 129], ratio)
    for heads in sorted({1, ratio}):
        for splits in (1, 8):
            for vector in (False, True):
                output = candidate(inputs, heads, splits, vector)
                assert mx.array_equal(output[1], mx.zeros_like(output[1])).item()
                assert mx.max(mx.abs(output - reference)).item() < 0.01
