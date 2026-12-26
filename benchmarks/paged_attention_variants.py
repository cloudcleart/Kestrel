"""Compare paged BF16 decode schedules without changing production dispatch."""

import argparse
from functools import lru_cache, partial
import json
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import numpy as np

from tiny_llm.kernels.attention import paged_attention

# Each SIMD group accumulates 128 features in 32 float4 registers per head.
# A partition owns a contiguous range of logical pages. Multiple query heads
# sharing a KV head can reuse each load before the next token is visited.
SCAN = """
    uint lane = thread_position_in_threadgroup.x % 32;
    uint simd = thread_position_in_threadgroup.x / 32;
    uint row = threadgroup_position_in_grid.x * G;
    uint part = threadgroup_position_in_grid.y;
    uint batch = row / H;
    uint kv = (row % H) / (H / K);
    uint n = lengths[batch];
    uint pages = (n + 127) / 128;
    uint start = pages * part / P;
    uint end = pages * (part + 1) / P;
    float4 query[G], acc[G];
    float peak[G], denom[G];
    for (uint h = 0; h < G; h++) {
        uint i = (row + h) * 128 + lane * 4;
        query[h] = float4(q[i], q[i+1], q[i+2], q[i+3]);
        acc[h] = 0;
        peak[h] = -INFINITY;
        denom[h] = 0;
    }
    for (uint page = start; page < end; page++) {
        uint physical = table[batch * W + page];
        uint live = min(128u, n - page * 128);
        for (uint slot = simd; slot < live; slot += 8) {
            size_t i = ((size_t(physical) * K + kv) * 128 + slot) * 128 + lane * 4;
            float4 k, v;
            if constexpr (VEC) {
                k = float4(*reinterpret_cast<device const bfloat4*>(keys + i));
                v = float4(*reinterpret_cast<device const bfloat4*>(vals + i));
            } else {
                k = float4(keys[i],keys[i+1],keys[i+2],keys[i+3]);
                v = float4(vals[i],vals[i+1],vals[i+2],vals[i+3]);
            }
            for (uint h = 0; h < G; h++) {
                float score = simd_sum(dot(query[h], k)) * 0.08838834764831845f;
                float m = max(peak[h], score);
                float a = exp(peak[h] - m);
                float b = exp(score - m);
                acc[h] = a * acc[h] + b * v;
                denom[h] = a * denom[h] + b;
                peak[h] = m;
            }
        }
    }
    threadgroup float4 tile[G * 8 * 32];
    threadgroup float2 stats[G * 8];
    for (uint h = 0; h < G; h++) {
        uint index = h * 8 + simd;
        tile[index * 32 + lane] = acc[h];
        if (!lane) stats[index] = float2(peak[h], denom[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd >= G) return;
    uint base = simd * 8;
    float m = -INFINITY;
    for (uint j = 0; j < 8; ++j) m = max(m, stats[base+j].x);
    float4 numerator = 0;
    float sum = 0;
    for (uint j = 0; j < 8; ++j) {
        float2 t = stats[base+j];
        if (t.y > 0) {
            float a = exp(t.x - m);
            numerator += a * tile[(base+j)*32 + lane];
            sum += a * t.y;
        }
    }
    if constexpr (P > 1) {
        uint dst = ((row+simd)*P + part) * 130;
        if (!lane) {
            out[dst+128] = T(m);
            out[dst+129] = T(sum);
        }
        for (uint j=0; j<4; j++) out[dst + lane*4+j] = T(numerator[j]);
    } else {
        uint dst = (row+simd)*128 + lane*4;
        for (uint j=0; j<4; j++) out[dst+j] = T(sum > 0 ? numerator[j]/sum : 0.f);
    }
"""
MERGE = """
    uint lane = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.x;
    auto src = parts + row * P * 130;
    float m = -INFINITY;
    for (uint i=0; i<P; i++) m = max(m, src[i*130+128]);
    float4 acc = 0;
    float sum = 0;
    for (uint i=0; i<P; i++) {
        float d = src[i*130+129];
        if (d > 0) {
            float a = exp(src[i*130+128] - m);
            sum += a*d;
            for (uint j=0; j<4; j++) acc[j] += a*src[i*130+lane*4+j];
        }
    }
    for (uint j=0; j<4; j++) out[row*128+lane*4+j] = T(sum > 0 ? acc[j]/sum : 0.f);
"""


@lru_cache
def kernels():
    """Build MLX runtime kernels once per process."""
    return (
        mx.fast.metal_kernel(
            name="page_scan",
            input_names=["q", "keys", "vals", "table", "lengths"],
            output_names=["out"],
            source=SCAN,
        ),
        mx.fast.metal_kernel(
            name="page_reduce",
            input_names=["parts"],
            output_names=["out"],
            source=MERGE,
        ),
    )


def candidate(inputs, g, p, vector):
    """Run on validated contiguous, aligned BF16 inputs with page size 128."""
    q, k, v, table, lengths = inputs
    b, h, _, _ = q.shape
    scan, merge = kernels()
    dtype = mx.float32 if p > 1 else mx.bfloat16
    shape = (b * h, p, 130) if p > 1 else q.shape
    result = scan(
        inputs=inputs,
        grid=(b * h // g * 256, p, 1),
        threadgroup=(256, 1, 1),
        template=[
            ("T", dtype),
            ("G", g),
            ("P", p),
            ("H", h),
            ("K", k.shape[1]),
            ("W", table.shape[1]),
            ("VEC", vector),
        ],
        output_shapes=[shape],
        output_dtypes=[dtype],
    )[0]
    if p == 1:
        return result
    return merge(
        inputs=[result],
        grid=(b * h * 32, 1, 1),
        threadgroup=(32, 1, 1),
        template=[("P", p), ("T", mx.bfloat16)],
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]


def fixture(lengths, ratio):
    """Shuffle physical pages, fill padding with NaN and build a dense oracle."""
    h = 16
    kv = h // ratio
    b = len(lengths)
    width = max(1, (max(lengths) + 127) // 128)
    order = np.random.default_rng(42).permutation(b * width)
    table = np.full((b, width), -1, np.int32)
    q = mx.random.normal((b, h, 1, 128)).astype(mx.bfloat16)
    keys, vals = [
        mx.random.normal((b, kv, width * 128, 128)).astype(mx.bfloat16)
        for _ in range(2)
    ]
    refs = []
    for i, n in enumerate(lengths):
        pages = (n + 127) // 128
        table[i, :pages] = order[i * width : i * width + pages]
        if n == 0:
            refs.append(mx.zeros_like(q[i : i + 1]))
        else:
            refs.append(
                mx.fast.scaled_dot_product_attention(
                    q[i : i + 1].astype(mx.float32),
                    keys[i : i + 1, :, :n].astype(mx.float32),
                    vals[i : i + 1, :, :n].astype(mx.float32),
                    scale=128**-0.5,
                )
            )
    lens = mx.array(lengths, mx.int32)
    valid = mx.arange(width * 128)[None, None, :, None] < lens[:, None, None, None]

    def pack(x):
        """Place logical pages in the shuffled pool."""
        padded = mx.where(valid, x, mx.array(float("nan"), x.dtype))
        pages = padded.reshape(b, kv, width, 128, 128).transpose(0, 2, 1, 3, 4)
        return mx.contiguous(
            pages.reshape(-1, kv, 128, 128)[mx.array(np.argsort(order), mx.int32)]
        )

    inputs = [q, pack(keys), pack(vals), mx.array(table), lens]
    ref = mx.concatenate(refs)
    mx.eval(*inputs, ref, keys, vals)
    return (
        inputs,
        ref,
        partial(
            mx.fast.scaled_dot_product_attention,
            q,
            keys[:, :, : max(lengths)],
            vals[:, :, : max(lengths)],
            scale=128**-0.5,
        ),
    )


def compare(n, b, ratio, repeats, dispatch_only=False):
    """Validate before timing and rotate the order of all schedules."""
    inputs, ref, dense = fixture([n] * b, ratio)
    methods = {"current": partial(paged_attention, *inputs, 128), "sdpa": dense}
    # A padded table with 33 slots selects the original general schedule,
    # keeping the same aligned Q/K/V and live logical-to-physical page IDs.
    if inputs[3].shape[1] <= 32:
        padded = mx.pad(
            inputs[3], [(0, 0), (0, 33 - inputs[3].shape[1])], constant_values=-1
        )
        mx.eval(padded)
        methods["original"] = partial(
            paged_attention, *inputs[:3], padded, inputs[4], 128
        )
        if not mx.array_equal(methods["original"](), methods["current"]()).item():
            raise ValueError(f"Dispatch changed BF16 results at length {n}")
    for g in () if dispatch_only else sorted({1, ratio}):
        for p in (1, 4, 8, 16):
            for vector in (False, True):
                methods[f"g{g}p{p}v{int(vector)}"] = partial(
                    candidate, inputs, g, p, vector
                )
    timings = {name: [] for name in methods}
    errors = {}
    for name, fn in methods.items():
        out = fn()
        errors[name] = mx.max(mx.abs(out - ref)).item()
        if not errors[name] < 0.01:
            raise ValueError((n, name, errors[name]))
        mx.eval(fn())
    names = list(methods)
    for i in range(repeats):
        for name in names:
            mx.synchronize()
            start = perf_counter_ns()
            mx.eval(methods[name]())
            mx.synchronize()
            timings[name].append((perf_counter_ns() - start) / 1000)
        names = names[1:] + names[:1]
    print(
        json.dumps(
            dict(
                n=n,
                b=b,
                ratio=ratio,
                us={k: round(median(v), 1) for k, v in timings.items()},
                errors=errors,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lengths",
        nargs="+",
        type=int,
        default=[128, 511, 512, 513, 896, 897, 1024, 2048, 4096],
    )
    parser.add_argument("--repeats", type=int, default=18)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--ratio", type=int, choices=[1, 2, 4], default=2)
    parser.add_argument("--dispatch-only", action="store_true")
    args = parser.parse_args()
    if min(*args.lengths, args.repeats, args.batch) < 1:
        parser.error("Lengths, repetitions and batch size must be positive")
    mx.random.seed(42)
    for n in args.lengths:
        compare(n, args.batch, args.ratio, args.repeats, args.dispatch_only)
