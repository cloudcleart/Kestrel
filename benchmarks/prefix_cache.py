"""Replay a generated Qwen3 conversation with identical rendered prompts."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import mlx.core as mx

from benchmarks.adapters import create_adapter
from tiny_llm.models.qwen3.paged_model import Qwen3PagedModel
from tiny_llm.serving import SamplingParams, ServingEngine


class _ReplayModel(Qwen3PagedModel):
    """Record actual forward lengths for single-output requests."""

    def __call__(self, inputs, *args, **kwargs):
        self.processed += inputs.shape[1]
        return super().__call__(inputs, *args, **kwargs)

    processed = 0


class _VerifyModel(_ReplayModel):
    """Collect final-position logits outside timed runs."""

    def _forward(self, *args, **kwargs):
        logits = super()._forward(*args, **kwargs)
        self.rows.append(logits[:, -1, :])
        return logits


def verify(engine, model, prompts):
    """Compare every emitted prediction with an uncached replay."""
    reference = []
    for enabled in (False, True):
        with engine(enabled) as run:
            for i, (prompt, _, _) in enumerate(prompts):
                model.rows = []
                tokens = [
                    c.token_id for c in run.stream(prompt, SamplingParams(max_tokens=8))
                ]
                rows = mx.stack(model.rows[-len(tokens) :])
                mx.eval(rows)
                if not enabled:
                    reference.append((tokens, rows))
                else:
                    ids, expected = reference[i]
                    if ids != tokens or not mx.array_equal(rows, expected).item():
                        raise RuntimeError(f"Prediction drift at turn {i + 1}")
                    print(
                        json.dumps(dict(turn=i + 1, equal_steps=len(ids))), flush=True
                    )


def conversation(engine):
    """Generate assistant turns once, then reuse the exact prompts in each arm."""
    path = (
        Path(__file__).resolve().parents[1]
        / "docs/evolution/05-first-decode-latency.md"
    )
    text = path.read_text().split("## 实验")[0][:600]
    messages = []
    previous = []
    for question in (
        text + "\n请概括这个问题。",
        "为什么第一步会变慢？",
        "如何验证优化是否生效？",
    ):
        messages.append(dict(role="user", content=question))
        prompt = engine.render_chat_prompt(messages)
        tokens = engine.tokenizer.encode(prompt, add_special_tokens=False)
        common = 0
        for a, b in zip(previous, tokens):
            if a != b:
                break
            common += 1
        yield prompt, len(tokens), common
        previous = tokens
        answer = engine.generate(prompt, SamplingParams(max_tokens=48))
        messages.append(dict(role="assistant", content=answer.text))


def main():
    """Measure from submission through the first output, including tokenization."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Need at least one repeat")
    adapter = create_adapter("kestrel-paged")
    adapter.load_model("Qwen/Qwen3-0.6B-MLX-4bit", offline=True)
    model = (_VerifyModel if args.verify else _ReplayModel)(
        adapter._model.mlx_model, unified_pages=True
    )
    if args.verify:
        model.rows = []

    def engine(enabled=False):
        options = {"prefix_cache_pages": 16} if enabled else {}
        return ServingEngine(
            model, adapter.tokenizer, max_seq_len=2048, max_batch_size=1, **options
        )

    try:
        with engine() as base:
            prompts = list(conversation(base))
        if args.verify:
            verify(engine, model, prompts)
            return
        modes = ["off"] if args.baseline else ["off", "cold", "warm"]
        expected = {}
        for rep in range(args.repeats):
            for mode in modes[rep % len(modes) :] + modes[: rep % len(modes)]:
                with engine(mode != "off") as run:
                    for turn, (prompt, n, common) in enumerate(prompts):
                        if mode == "cold":
                            run.prefix_cache.clear()
                        model.processed = 0
                        start = perf_counter_ns()
                        run.submit(prompt, SamplingParams(max_tokens=1))
                        chunks = []
                        while not chunks:
                            chunks = run.step()
                        elapsed = (perf_counter_ns() - start) / 1e6
                        token = chunks[0].token_id
                        if expected.setdefault(turn, token) != token:
                            raise RuntimeError("First token drift")
                        retained = len(model.page_pools[0].used_page_ids)
                        page_bytes = sum(
                            pool.storage_nbytes // pool.capacity
                            for pool in model.page_pools
                        )
                        print(
                            json.dumps(
                                dict(
                                    rep=rep,
                                    mode=mode,
                                    turn=turn + 1,
                                    prompt=n,
                                    common=common,
                                    hit=n - model.processed,
                                    processed=model.processed,
                                    ttft_ms=elapsed,
                                    retained=retained,
                                    retained_mib=retained * page_bytes / (1 << 20),
                                    token=token,
                                )
                            ),
                            flush=True,
                        )
                if any(p.used_page_ids for p in model.page_pools):
                    raise RuntimeError("Pages still held after engine shutdown")
    finally:
        adapter.cleanup()


if __name__ == "__main__":
    main()
