"""Compare Python ThreadingHTTPServer against Rust kestrel-gateway + UDS worker."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
from statistics import median
import subprocess
import tempfile
import threading
import time
import urllib.request

import mlx.core as mx

from benchmarks.adapters import create_adapter
from tiny_llm.models.qwen3.paged_model import Qwen3PagedModel
from tiny_llm.serving import ServingEngine, ServingWorker, create_http_server


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _stream_sse(base_url: str, prompt: str, max_tokens: int) -> tuple[str, float, float]:
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(
            {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": True,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms = None
    parts: list[str] = []
    with urllib.request.urlopen(req, timeout=30) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            payload = line.removeprefix("data: ")
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            delta = chunk["choices"][0]["delta"].get("content", "")
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000
            if delta:
                parts.append(delta)
    total_ms = (time.perf_counter() - t0) * 1000
    return "".join(parts), ttft_ms or total_ms, total_ms


def _run_burst(base_url: str, prompts: list[str], max_tokens: int):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        futs = [pool.submit(_stream_sse, base_url, p, max_tokens) for p in prompts]
        rows = [f.result() for f in futs]
    elapsed_s = time.perf_counter() - t0
    texts = [r[0] for r in rows]
    ttfts = [r[1] for r in rows]
    totals = [r[2] for r in rows]
    return texts, {
        "requests_per_s": round(len(prompts) / elapsed_s, 3),
        "ttft_p50_ms": round(median(ttfts), 2),
        "total_p50_ms": round(median(totals), 2),
        "total_max_ms": round(max(totals), 2),
    }


def _bench_python_http(weights, tokenizer, prompts: list[str], max_tokens: int):
    model = Qwen3PagedModel(weights, unified_pages=True)
    with ServingEngine(
        model,
        tokenizer,
        max_batch_size=4,
        max_seq_len=512,
        prefill_step=128,
        grouped_sampling=True,
        model_name="qwen3-0.6b",
    ) as engine:
        server = create_http_server(engine, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            texts, stats = _run_burst(f"http://127.0.0.1:{port}", prompts, max_tokens)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
    page_stats = model.page_coordinator.page_stats()
    mx.clear_cache()
    if page_stats["active_pages"] or page_stats["pending_pages"]:
        raise RuntimeError(f"Python HTTP leaked pages: {page_stats}")
    return texts, stats


def _bench_rust_gateway(
    gw_bin: Path, weights, tokenizer, prompts: list[str], max_tokens: int
):
    model = Qwen3PagedModel(weights, unified_pages=True)
    # Materialize weights on creating thread before serving from worker thread.
    warm = model.create_kv_cache()
    model(mx.array([[1]], dtype=mx.int32), 0, warm, logits_to_keep=1)
    for c in warm:
        c.release()

    with ServingEngine(
        model,
        tokenizer,
        max_batch_size=4,
        max_seq_len=512,
        prefill_step=128,
        grouped_sampling=True,
        model_name="qwen3-0.6b",
    ) as engine:
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="kestrel-bench-") as tmp:
            sock_path = Path(tmp) / "worker.sock"
            worker = ServingWorker(engine, sock_path)
            worker.start()
            w_thread = threading.Thread(
                target=worker.serve_forever, kwargs={"idle_timeout": 0.002}, daemon=True
            )
            w_thread.start()
            port = _free_port()
            gw_proc = subprocess.Popen(
                [
                    str(gw_bin),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--worker-socket",
                    str(sock_path),
                    "--stream-window",
                    "4",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            base_url = f"http://127.0.0.1:{port}"
            try:
                deadline = time.time() + 10.0
                while True:
                    try:
                        with urllib.request.urlopen(f"{base_url}/health", timeout=1):
                            break
                    except Exception:
                        if time.time() > deadline:
                            raise
                        time.sleep(0.02)
                texts, stats = _run_burst(base_url, prompts, max_tokens)
            finally:
                gw_proc.terminate()
                try:
                    gw_proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    gw_proc.kill()
                worker.stop()
                w_thread.join(timeout=3)
    page_stats = model.page_coordinator.page_stats()
    mx.clear_cache()
    if page_stats["active_pages"] or page_stats["pending_pages"]:
        raise RuntimeError(f"Rust gateway leaked pages: {page_stats}")
    return texts, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    gw_bin = repo_root / "target" / "release" / "kestrel-gateway"
    if not gw_bin.exists():
        gw_bin = repo_root / "target" / "debug" / "kestrel-gateway"
    if not gw_bin.exists():
        raise FileNotFoundError("Build kestrel-gateway first with cargo build --release")

    prompts = [
        "Explain continuous batching in two sentences.",
        "List three reasons to use Unix domain sockets for local IPC.",
        "Describe how paged KV caches avoid fragmentation.",
        "Explain streaming backpressure in HTTP SSE servers.",
    ]

    adapter = create_adapter("kestrel-paged")
    adapter.load_model("Qwen/Qwen3-0.6B-MLX-4bit", offline=True)
    try:
        weights = adapter._model.mlx_model
        tokenizer = adapter.tokenizer
        # Warmup once.
        _bench_python_http(weights, tokenizer, prompts[:1], 4)

        results = {"python_http": [], "rust_gateway": []}
        reference = None
        for rep in range(args.repeats):
            order = (
                ("python_http", "rust_gateway")
                if rep % 2 == 0
                else ("rust_gateway", "python_http")
            )
            for mode in order:
                if mode == "python_http":
                    texts, stats = _bench_python_http(
                        weights, tokenizer, prompts, args.tokens
                    )
                else:
                    texts, stats = _bench_rust_gateway(
                        gw_bin, weights, tokenizer, prompts, args.tokens
                    )
                if reference is None:
                    reference = texts
                elif texts != reference:
                    raise RuntimeError(f"Output drift in {mode} rep {rep}")
                results[mode].append(stats)
                print(json.dumps(dict(mode=mode, rep=rep, **stats)), flush=True)

        for mode, rows in results.items():
            summary = {
                "mode": mode,
                "summary": {
                    "requests_per_s": round(median(r["requests_per_s"] for r in rows), 3),
                    "ttft_p50_ms": round(median(r["ttft_p50_ms"] for r in rows), 2),
                    "total_p50_ms": round(median(r["total_p50_ms"] for r in rows), 2),
                    "total_max_ms": round(median(r["total_max_ms"] for r in rows), 2),
                },
            }
            print(json.dumps(summary), flush=True)
    finally:
        adapter.cleanup()


if __name__ == "__main__":
    main()
