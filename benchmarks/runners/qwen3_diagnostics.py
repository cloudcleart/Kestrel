"""Opt-in single-request Qwen3 ablations, never used by the timed runners."""

from contextlib import ExitStack
from unittest.mock import patch

import mlx.core as mx
from mlx_lm.models.qwen3 import swiglu

from tiny_llm.models.qwen3 import paged_model
from tiny_llm.runtime.paged_kv_cache import TinyKvPagedCache

from .correctness import _collect, _compare_rows


def _dense_sdpa(q, keys, values, table, lengths, page_size, *, scale, mask):
    """Read live pages in logical order and change only the attention operator."""
    length = lengths.item()
    pages = table[0, : (length + page_size - 1) // page_size]

    def gather(x):
        """Assemble a single dense sequence, excluding unfilled tail slots."""
        return (
            x[pages]
            .transpose(1, 0, 2, 3)
            .reshape(1, x.shape[1], -1, x.shape[3])[:, :, :length]
        )

    return mx.fast.scaled_dot_product_attention(
        q, gather(keys), gather(values), scale=scale, mask=mask
    )


def _rope(op, x, offset):
    """Adapt Kestrel's sequence-major input to MLX head-major RoPE."""
    return mx.fast.rope(
        x.transpose(0, 2, 1, 3),
        op.dims,
        traditional=op.traditional,
        base=op.base,
        scale=1.0,
        offset=offset,
    ).transpose(0, 2, 1, 3)


def _norm(op, x):
    """Use the same weights and epsilon with MLX RMSNorm."""
    return mx.fast.rms_norm(x, op.weight, op.eps)


def _max_error(left, right):
    """Compare equal-shaped tensors in FP32."""
    if left.shape != right.shape:
        raise ValueError("Diagnostic shape mismatch")
    return mx.max(mx.abs(left.astype(mx.float32) - right.astype(mx.float32))).item()


def _prefill(adapter, sample):
    """Trace prefill drift and isolate projections on identical MLX activations."""
    model = adapter._model
    reference = model.mlx_model.model
    tokens = mx.array([sample.prompt_token_ids], dtype=mx.int32)
    x, y = model.embedding(tokens), reference.embed_tokens(tokens)
    errors = {"embedding": _max_error(x, y), "layers": []}
    caches = adapter.create_cache()
    try:
        for index, (layer, native) in enumerate(
            zip(model.layers_inner, reference.layers, strict=True)
        ):
            hidden = native.input_layernorm(y)
            qkv = {
                name: _max_error(
                    paged_model.quantized_linear(
                        hidden, getattr(layer.self_attn, "w" + name)
                    ),
                    getattr(native.self_attn, name + "_proj")(hidden),
                )
                for name in ("q", "k", "v")
            }
            x = layer(x, 0, caches[index], mask="causal")
            y = native(y, mask="causal")
            errors["layers"].append(
                {
                    "index": index,
                    "projection_max_abs": qkv,
                    "block_max_abs": _max_error(x, y),
                }
            )
        last = reference.norm(y)[:, -1:, :]
        if model.w_lm_head is None:
            errors["head"] = _max_error(
                model.embedding.as_linear(last), reference.embed_tokens.as_linear(last)
            )
        else:
            errors["head"] = _max_error(
                paged_model.quantized_linear(last, model.w_lm_head),
                model.mlx_model.lm_head(last),
            )
    finally:
        adapter.reset_cache(caches, reset_pools=True)
    return errors


def diagnose_paged(adapter, sample, ids, rows):
    """Measure isolated substitutions and check every paged append against its input."""
    model = adapter._model
    result = {"prefill": _prefill(adapter, sample), "substitutions": {}}
    original = TinyKvPagedCache.update_and_fetch_paged
    writes = []

    def checked_append(cache, key, value, **kwargs):
        """Read back each new KV suffix immediately before its attention call."""
        metadata = original(cache, key, value, **kwargs)
        actual_k, actual_v = cache.gather_dense()
        n = key.shape[2]
        writes.append(
            max(
                _max_error(actual_k[:, :, -n:], key),
                _max_error(actual_v[:, :, -n:], value),
            )
        )
        return metadata

    replacements = {
        "embedding": (model, "embedding", model.mlx_model.model.embed_tokens),
        "norm": (paged_model.FastRMSNorm, "__call__", _norm),
        "rope": (paged_model.FastRoPE, "__call__", _rope),
        "swiglu": (paged_model, "swiglu", swiglu),
        "attention": (paged_model, "paged_attention", _dense_sdpa),
    }
    for label in [*replacements, "all"]:
        with ExitStack() as stack:
            if label == "all":
                stack.enter_context(
                    patch.object(
                        TinyKvPagedCache, "update_and_fetch_paged", checked_append
                    )
                )
            for name, args in replacements.items():
                if name == label or label == "all":
                    stack.enter_context(patch.object(*args))
            _, trial = _collect(adapter, sample, len(ids), ids)
            metric, detail = _compare_rows(rows, trial)
            result["substitutions"][label] = {
                **metric.to_dict(),
                "first_mismatch_index": detail["first_mismatch_index"],
            }
    result["kv_writes"] = len(writes)
    result["kv_max_abs"] = max(writes)
    return result
