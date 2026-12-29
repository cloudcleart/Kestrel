"""Compare unified page managers and actual UDS worker paths offline.

Run with `pdm run python -m benchmarks.rust_runtime_bench --mode synthetic`
or `--mode model` for a cached Qwen snapshot. Both need Kestrel's MLX runtime
and the release kestrel_core extension. Each row runs in a fresh process.
TTFT is time to first token ID, including queueing from simultaneous arrival.
IPC includes client framing and worker tokenization but excludes gateway work.
CPU probes and tracemalloc each replay one extra burst outside timing. RSS
is the process high-water mark through the last measured burst, including load.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
import argparse
import gc
import hashlib
import json
import multiprocessing
from pathlib import Path
import resource
import socket
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter_ns, process_time_ns, thread_time_ns
import tracemalloc
from unittest.mock import patch

import mlx.core as mx

from benchmarks.metrics import percentile
from benchmarks.metrics.latency import tail_confidence
from benchmarks.prefix_concurrency import prompt
from tiny_llm.models.qwen3.paged_model import Qwen3PagedModel
from tiny_llm.serving import SamplingParams, ServingEngine, ServingWorker, worker
from tiny_llm.serving import engine as engine_module
from tiny_llm.serving.worker import encode_frame, pop_frame

CASES = ("python", "rust", "uds-text", "uds-ids")
BATCH = 4
PREFIX_PAGES = 6


class _Detokenizer:
    """Render a synthetic token as a single printable character."""

    text = ""

    def add_token(self, token):
        """Append one character to the current stream.

        Args:
            token: Sampled synthetic token ID.
        """
        self.text += chr(32 + token % 95)


class _Tokenizer:
    """Encode ASCII prompts without tokenizer files or a remote vocabulary."""

    detokenizer = _Detokenizer()

    def encode(self, text, add_special_tokens=False):
        """Encode an ASCII prompt.

        Args:
            text: Synthetic session history and turn number.
            add_special_tokens: Ignored because the vocabulary has no special IDs.

        Returns:
            One token ID per ASCII byte.
        """
        return list(text.encode("ascii"))


def _weights(args):
    """Build seeded local weights or resolve a strictly offline snapshot.

    Args:
        args: Parsed mode and model identifier.

    Returns:
        MLX weights, tokenizer, page size and model revision.
    """
    if args.mode == "model":
        from mlx_lm import load
        from benchmarks.adapters.base import resolve_local_model_path

        _, path, revision = resolve_local_model_path(args.model, offline=True)
        weights, tokenizer = load(path)
        return weights, tokenizer, 128, revision

    import mlx.nn as nn
    from mlx_lm.models.qwen3 import Model, ModelArgs

    mx.random.seed(401)
    weights = Model(
        ModelArgs(
            model_type="qwen3",
            hidden_size=128,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=2,
            num_key_value_heads=1,
            rms_norm_eps=1e-5,
            vocab_size=128,
            max_position_embeddings=256,
            rope_theta=10000,
            head_dim=64,
            tie_word_embeddings=True,
        )
    )
    weights.set_dtype(mx.bfloat16)
    nn.quantize(weights, group_size=128, bits=4)
    mx.eval(weights.parameters())
    return weights, _Tokenizer(), 16, "synthetic-seed-401"


def _trace(args, tokenizer, size):
    """Prepare four hot sessions and a rotating pair for each six-way burst.

    Args:
        args: Trace lengths and mode.
        tokenizer: Same tokenizer used on the worker.
        size: Tokens in one shared page.

    Yields:
        Requests keyed by their position in the burst.
    """
    blocks = {}
    for wave in range(args.warmup + args.waves):
        rotating = 4 + 2 * (wave % 3)
        requests = {}
        for i, session in enumerate((0, 1, 2, 3, rotating, rotating + 1)):
            text = (
                prompt(tokenizer, session, wave)
                if args.mode == "model"
                else f"{session:016d} {wave:04d}"
            )
            ids = tokenizer.encode(text, add_special_tokens=False)
            block = tuple(ids[:size])
            if (
                not size < len(ids) < 2 * size
                or blocks.setdefault(session, block) != block
            ):
                raise ValueError("Expected one stable prefix page and a private tail")
            if len(set(blocks.values())) != len(blocks):
                raise ValueError("Session prefixes unexpectedly collide")
            requests[str(i)] = (text, ids)
        yield requests


def _receive(sock, buffer):
    """Read one complete protocol frame, retaining subsequent bytes.

    Args:
        sock: Connected worker socket.
        buffer: Mutable receive buffer for this burst.

    Returns:
        The next decoded protocol message.

    Raises:
        EOFError: The worker disconnected before sending a full frame.
        RuntimeError: The worker sent an error response.
    """
    while (frame := pop_frame(buffer)) is None:
        chunk = sock.recv(65536)
        if not chunk:
            raise EOFError("Worker disconnected")
        buffer.extend(chunk)
    if frame["type"] == "error":
        raise RuntimeError(frame)
    return frame


@contextmanager
def _connection(engine):
    """Open one persistent UDS connection outside the measured interval.

    Args:
        engine: Engine driven exclusively by the worker thread.

    Yields:
        Connected client socket after protocol negotiation.

    Raises:
        RuntimeError: Handshake or worker shutdown failed.
    """
    with TemporaryDirectory(dir="/tmp") as directory:
        path = Path(directory) / "worker.sock"
        server = ServingWorker(engine, path)
        server.start()
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(60)
                sock.connect(str(path))
                sock.sendall(
                    encode_frame(
                        dict(
                            type="hello",
                            conn_gen=1,
                            protocol_version=worker.PROTOCOL_VERSION,
                        )
                    )
                )
                if _receive(sock, bytearray())["type"] != "ready":
                    raise RuntimeError("UDS handshake failed")
                yield sock
        finally:
            server.stop()
            thread.join(timeout=5)
            if thread.is_alive():
                raise RuntimeError("Worker did not stop")


def _events(engine, sock, case, requests, params):
    """Submit one burst and stream the direct or wire responses.

    Args:
        engine: Unified engine for the current case.
        sock: Connected worker socket or None for direct engine calls.
        case: Path deciding whether to send text or precomputed IDs.
        requests: Request IDs mapped to equivalent text and token prompts.
        params: Greedy generation limits.

    Yields:
        Request ID, token ID, terminal reason and text at delivery.

    Raises:
        RuntimeError: The scheduler stalled or emitted an unexpected frame.
    """
    if sock is None:
        for rid, (_, ids) in requests.items():
            engine.submit_tokens(ids, params, request_id=rid)
        while engine.has_pending_work():
            if not engine.has_runnable_work():
                raise RuntimeError("Engine stalled")
            for c in engine.step():
                yield c.request_id, c.token_id, c.finish_reason, c.delta_text
        return

    frames = []
    for rid, (text, ids) in requests.items():
        fields = {"prompt": text} if case == "uds-text" else {"prompt_tokens": ids}
        frames.append(
            encode_frame(
                dict(
                    type="submit",
                    request_id=rid,
                    conn_gen=1,
                    max_tokens=params.max_tokens,
                    **fields,
                )
            )
        )
    sock.sendall(b"".join(frames))
    buffer = bytearray()
    pending = set(requests)
    while pending:
        frame = _receive(sock, buffer)
        rid = frame["request_id"]
        if frame["type"] == "token":
            yield rid, frame["token_id"], None, frame["text"]
        elif frame["type"] == "finished":
            pending.remove(rid)
            yield rid, None, frame["finish_reason"], frame["final_text"]
        else:
            raise RuntimeError(frame)


def _pages(engine):
    """Validate scheduler state and independent physical counts.

    Args:
        engine: Engine after a burst or shutdown.

    Returns:
        Logical page and in-flight reference counts.

    Raises:
        RuntimeError: Pages were lost or requests remain live.
    """
    stats = engine.stats()["page_stats"]
    if (
        engine.has_pending_work()
        or stats["in_flight_refs"]
        or stats["active_pages"]
        or stats["pending_pages"]
        or stats["cached_pages"] != len(engine.prefix_cache.pages)
        or stats["total_pages"] != stats["cached_pages"] + stats["free_pages"]
        or any(
            len(pool.used_page_ids) != stats["cached_pages"]
            for pool in engine.model.page_pools
        )
    ):
        raise RuntimeError(f"Page leak or invalid accounting: {stats}")
    return stats


def _burst(engine, sock, case, requests, params):
    """Time simultaneous arrivals through final delivery, excluding validation.

    Args:
        engine: Engine under test.
        sock: Worker connection or None for direct engine calls.
        case: Matrix row selecting the expected response format.
        requests: One burst from the deterministic trace.
        params: Shared greedy sampling parameters.

    Returns:
        Wall and CPU nanoseconds, request latencies in ms and ordered outputs.

    Raises:
        RuntimeError: Output is incomplete or text rendering is inconsistent.
    """
    tokens = {rid: [] for rid in requests}
    first, finished, reasons = {}, {}, {}
    chars = 0
    cpu = process_time_ns()
    start = perf_counter_ns()
    for rid, token, reason, text in _events(engine, sock, case, requests, params):
        elapsed = perf_counter_ns() - start
        chars += len(text)
        if token is not None:
            first.setdefault(rid, elapsed / 1e6)
            tokens[rid].append(token)
        if reason is not None:
            finished[rid] = elapsed / 1e6
            reasons[rid] = reason
    wall = perf_counter_ns() - start
    cpu = process_time_ns() - cpu
    if first.keys() != requests.keys() or finished.keys() != requests.keys():
        raise RuntimeError("Missing first token or terminal response")
    if bool(chars) != (case != "uds-ids"):
        raise RuntimeError("Unexpected detokenization behavior")
    _pages(engine)
    return dict(
        wall=wall,
        cpu=cpu,
        first=list(first.values()),
        latency=list(finished.values()),
        tokens=sum(map(len, tokens.values())),
        output=(tokens, reasons),
    )


def _diagnose(engine, sock, case, burst, params):
    """Measure worker codec and detokenization CPU on one extra warm burst.

    Args:
        engine: Engine used for the timed trace.
        sock: Worker connection or None for direct engine calls.
        case: Matrix row selecting the expected response format.
        burst: Requests to replay after timing.
        params: Greedy generation limits.

    Returns:
        CPU microseconds per request and wire response bytes per output token.

    Raises:
        RuntimeError: Token rendering ran on the wrong path.
    """
    counts = Counter()

    def probe(fn):
        """Wrap a worker function while keeping the client's imports unmodified."""

        def measured(*args, **kwargs):
            """Accumulate thread CPU time and encoded response bytes."""
            start = thread_time_ns()
            result = fn(*args, **kwargs)
            elapsed = thread_time_ns() - start
            counts[fn.__name__] += elapsed
            counts[fn.__name__ + "_calls"] += 1
            if isinstance(result, bytes):
                counts["response_bytes"] += len(result)
            return result

        return measured

    with (
        patch.object(worker, "encode_frame", probe(worker.encode_frame)),
        patch.object(worker, "pop_frame", probe(worker.pop_frame)),
        patch.object(
            ServingEngine, "_make_detokenizer", probe(ServingEngine._make_detokenizer)
        ),
        patch.object(
            engine_module._ActiveRequest,
            "_decode_delta",
            probe(engine_module._ActiveRequest._decode_delta),
        ),
    ):
        result = _burst(engine, sock, case, burst, params)
    if any(
        bool(counts[name + "_calls"]) != (case != "uds-ids")
        for name in ("_make_detokenizer", "_decode_delta")
    ):
        raise RuntimeError("Unexpected token rendering path")
    return dict(
        worker_codec_us_per_req=(counts["encode_frame"] + counts["pop_frame"])
        / 1e3
        / len(burst),
        detokenizer_init_us_per_req=counts["_make_detokenizer"] / 1e3 / len(burst),
        detokenize_us_per_req=counts["_decode_delta"] / 1e3 / len(burst),
        response_bytes_per_token=counts["response_bytes"] / result["tokens"],
    )


def _percentiles(values):
    """Compute queue-inclusive request percentiles.

    Args:
        values: Request latencies in milliseconds.

    Returns:
        P50, P95 and P99 latencies in milliseconds.
    """
    values = sorted(values)
    return {f"p{q}": percentile(values, q) for q in (50, 95, 99)}


def _engine(weights, tokenizer, size, backend, *, scheduler_backend="python"):
    """Create a fresh direct or worker engine for the shared burst workload.

    Args:
        weights: Loaded MLX model.
        tokenizer: Tokenizer for this workload.
        size: Page and prefill chunk length in tokens.
        backend: Python or Rust page manager.
        scheduler_backend: Batch planner to use with this page manager.

    Returns:
        An engine with its own empty KV pools and prefix cache.
    """
    model = Qwen3PagedModel(weights, unified_pages=True, page_size=size)
    return ServingEngine(
        model,
        tokenizer,
        max_batch_size=BATCH,
        max_seq_len=256,
        prefill_step=size,
        page_backend=backend,
        scheduler_backend=scheduler_backend,
        prefix_cache_pages=PREFIX_PAGES,
        grouped_sampling=True,
        prefetch=True,
    )


def _run(case, args):
    """Execute one isolated case and return its metrics and output digest.

    Args:
        case: Page backend or IPC path name.
        args: CLI benchmark configuration.

    Returns:
        JSON-compatible summary, with memory and CPU probes outside timing.
    """
    weights, tokenizer, size, revision = _weights(args)
    trace = list(_trace(args, tokenizer, size))
    params = SamplingParams(max_tokens=args.tokens)
    backend = "python" if case == "python" else "rust"
    with (
        _engine(weights, tokenizer, size, backend) as engine,
        _connection(engine) if case.startswith("uds") else nullcontext() as sock,
    ):
        for burst in trace[: args.warmup]:
            _burst(engine, sock, case, burst, params)
        measured = trace[args.warmup :]
        hits = []
        attach = engine.prefix_cache.attach

        def observe(caches, ids):
            """Record the actual number of tokens attached before prefill."""
            shared = attach(caches, ids)
            hits.append(shared)
            return shared

        gc.collect()
        with patch.object(engine.prefix_cache, "attach", observe):
            rows = [_burst(engine, sock, case, burst, params) for burst in measured]
        pages = _pages(engine)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        seconds = sum(row["wall"] for row in rows) / 1e9
        n = sum(map(len, measured))
        if len(hits) != n:
            raise RuntimeError("Missing prefix observations")
        diagnostics = _diagnose(engine, sock, case, measured[0], params)
        tracemalloc.start()
        try:
            gc.collect()
            before = tracemalloc.get_traced_memory()[0]
            _burst(engine, sock, case, measured[0], params)
            gc.collect()
            delta = tracemalloc.get_traced_memory()[0] - before
        finally:
            tracemalloc.stop()
    if _pages(engine)["cached_pages"]:
        raise RuntimeError("Engine retained pages after close")
    digest = json.dumps([row["output"] for row in rows], sort_keys=True)
    return dict(
        case=case,
        page_backend=backend,
        revision=revision,
        page_size=size,
        requests=n,
        p99_confidence=tail_confidence(n, 99),
        heap_probe_requests=len(measured[0]),
        output_sha256=hashlib.sha256(digest.encode()).hexdigest(),
        requests_per_s=n / seconds,
        tokens_per_s=sum(r["tokens"] for r in rows) / seconds,
        cpu_ms_per_req=sum(r["cpu"] for r in rows) / 1e6 / n,
        ttft_ms=_percentiles(x for r in rows for x in r["first"]),
        latency_ms=_percentiles(x for r in rows for x in r["latency"]),
        prefix_hit_rate=sum(bool(h) for h in hits) / n,
        prefix_token_hit_rate=sum(hits)
        / sum(len(ids) for b in measured for _, ids in b.values()),
        peak_rss_bytes=peak if sys.platform == "darwin" else peak * 1024,
        tracemalloc_delta_bytes=delta,
        post_drain=pages,
        **diagnostics,
    )


def _table(rows):
    """Print per-case wall time, process CPU, memory and page totals.

    Args:
        rows: Completed summaries in matrix order.
    """
    print(
        "case       req/s   tok/s   TTFT50   lat50   lat95   lat99   CPU/req   hit%   RSS MiB   heap KiB   pages T/A/P/C/F/refs"
    )
    for r in rows:
        p = r["post_drain"]
        counts = [
            p[f"{k}_pages"] for k in ("total", "active", "pending", "cached", "free")
        ]
        pages = "/".join(map(str, [*counts, p["in_flight_refs"]]))
        lat = r["latency_ms"]
        print(
            f"{r['case']:9} {r['requests_per_s']:6.1f} {r['tokens_per_s']:7.1f} "
            f"{r['ttft_ms']['p50']:8.2f} {lat['p50']:7.2f} {lat['p95']:7.2f} {lat['p99']:7.2f} "
            f"{r['cpu_ms_per_req']:9.2f} {r['prefix_hit_rate']:6.1%} "
            f"{r['peak_rss_bytes'] / 2**20:9.1f} {r['tracemalloc_delta_bytes'] / 1024:10.1f}   {pages}"
        )
    print(
        f"Timing in ms, {rows[0]['requests']} requests, P99 confidence {rows[0]['p99_confidence']}."
    )
    print("Separate single-burst heap and CPU probes (CPU us/req, bytes/output token)")
    for r in rows:
        print(
            f"{r['case']:9} codec {r['worker_codec_us_per_req']:.1f}   "
            f"detok init {r['detokenizer_init_us_per_req']:.1f}   "
            f"detokenize {r['detokenize_us_per_req']:.1f}   response {r['response_bytes_per_token']:.1f}"
        )


def main():
    """Run a reproducible matrix with fresh process RSS high-water marks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "model"), default="synthetic")
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B-MLX-4bit")
    parser.add_argument("--waves", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--reverse", action="store_true", help="Reverse case order")
    parser.add_argument("--json", type=Path, help="Write JSON here instead of stdout")
    args = parser.parse_args()
    if min(args.waves, args.warmup, args.tokens) < 1:
        parser.error("waves, warmup and tokens must be positive")
    rows = []
    for case in reversed(CASES) if args.reverse else CASES:
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            row = pool.submit(_run, case, args).result()
        if rows and row["output_sha256"] != rows[0]["output_sha256"]:
            raise RuntimeError(f"Token IDs or finish reasons differ for {case}")
        rows.append(row)
    report = json.dumps(
        dict(
            mode=args.mode,
            model=args.model if args.mode == "model" else None,
            waves=args.waves,
            warmup=args.warmup,
            max_tokens=args.tokens,
            slots=BATCH,
            prefix_cache_pages=PREFIX_PAGES,
            cases=rows,
        )
    )
    _table(rows)
    if args.json:
        args.json.write_text(report + "\n")
    else:
        print(report)


if __name__ == "__main__":
    main()
