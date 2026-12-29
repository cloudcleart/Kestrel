"""Chaos E2E test: compiled kestrel-gateway + real Python ServingWorker (Rust KV backend)."""

from __future__ import annotations

import http.client
from importlib.util import find_spec
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

# Standalone real Python ServingWorker script using ServingEngine(..., page_backend="rust")
# with unified pages and a tiny synthetic Qwen3 model (no HF model downloads).
_WORKER_SCRIPT = """
import signal
import sys
from pathlib import Path

import mlx.core as mx

from tests.utils import tiny_qwen3_mlx_model
from tiny_llm.models.qwen3.paged_model import Qwen3PagedModel
from tiny_llm.serving import ServingEngine, ServingWorker


class _DigitDetokenizer:
    def __init__(self, _inner=None) -> None:
        self.tokens: list[int] = []

    def add_token(self, token: int) -> None:
        self.tokens.append(int(token))

    def finalize(self) -> None:
        pass

    @property
    def text(self) -> str:
        return ",".join(str(t) for t in self.tokens)


class _ChatDigitTokenizer:
    eos_token_id = 999

    def __init__(self) -> None:
        self._tokenizer = object()
        self.detokenizer = _DigitDetokenizer()

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        for msg in reversed(messages):
            if msg.get("role") == "user":
                digits = "".join(ch for ch in msg.get("content", "") if ch.isdigit())
                return digits or "1234"
        return "1234"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        digits = [int(ch) for ch in text if ch.isdigit()]
        return digits or [1, 2, 3, 4]


sock_path = Path(sys.argv[1])
model_name = sys.argv[2]

model = Qwen3PagedModel(
    tiny_qwen3_mlx_model(num_hidden_layers=2),
    page_size=4,
    unified_pages=True,
)
warm = model.create_kv_cache()
model(mx.array([[1]], dtype=mx.int32), 0, warm, logits_to_keep=1)
for cache in warm:
    cache.release()

with ServingEngine(
    model,
    _ChatDigitTokenizer(),
    max_batch_size=4,
    max_seq_len=96,
    prefill_step=4,
    prefix_cache_pages=4,
    prefetch=True,
    grouped_sampling=True,
    page_backend="rust",
    model_name=model_name,
) as engine:
    assert engine.page_backend == "rust", f"unexpected backend: {engine.page_backend}"
    worker = ServingWorker(engine, sock_path)

    def _handle_term(_signum, _frame):
        worker.stop()

    signal.signal(signal.SIGTERM, _handle_term)
    worker.serve_forever(idle_timeout=0.005)
"""


def _gateway_binary() -> Path:
    """Locate the compiled ``kestrel-gateway`` binary, preferring release over debug.

    Returns:
        Path to the compiled ``kestrel-gateway`` executable.
    """
    for profile in ("release", "debug"):
        candidate = REPO_ROOT / "target" / profile / "kestrel-gateway"
        if candidate.exists():
            return candidate
    pytest.skip("kestrel-gateway binary not built")


def _require_kestrel_core() -> None:
    """Skip cleanly if the compiled PyO3 ``kestrel_core`` extension is unavailable."""
    so_path = REPO_ROOT / "target" / "release" / "kestrel_core.so"
    if not so_path.exists() and find_spec("kestrel_core") is None:
        pytest.skip("kestrel_core.so not built")


def _free_port() -> int:
    """Allocate an ephemeral free TCP port on localhost.

    Returns:
        Available TCP port number.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_json(url: str, *, payload: dict | None = None, timeout: float = 10.0) -> tuple[int, dict]:
    """Perform a simple HTTP GET/POST request and parse the JSON body even on HTTP errors.

    Args:
        url: Target HTTP endpoint URL.
        payload: Optional JSON body (triggers POST when provided, GET otherwise).
        timeout: Socket timeout in seconds.

    Returns:
        Tuple of ``(status_code, parsed_json_dict)``.
    """
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _wait_health_status(
    base_url: str,
    expected_status: int,
    *,
    expected_model: str | None = None,
    timeout: float = 15.0,
) -> dict:
    """Poll ``GET /health`` until it matches ``expected_status`` (and optional model name).

    Args:
        base_url: Gateway HTTP base URL.
        expected_status: Target HTTP status code (e.g., 200 or 503).
        expected_model: Optional expected model name in the JSON response.
        timeout: Maximum seconds to wait.

    Returns:
        The matched ``/health`` JSON payload.
    """
    deadline = time.monotonic() + timeout
    last: tuple[int | None, dict | str] = (None, "")
    while time.monotonic() < deadline:
        try:
            status, body = _http_json(f"{base_url}/health", timeout=2.0)
            last = (status, body)
            if status == expected_status and (
                expected_model is None or body.get("model") == expected_model
            ):
                return body
        except Exception as exc:
            last = (None, str(exc))
        time.sleep(0.05)
    raise AssertionError(
        f"/health did not reach status={expected_status} model={expected_model}; last={last}"
    )


def _wait_zero_page_leaks(base_url: str, *, timeout: float = 10.0) -> dict:
    """Poll ``GET /metrics`` until active work drains and verify zero KV page leaks.

    Args:
        base_url: Gateway HTTP base URL.
        timeout: Maximum seconds to wait for drain.

    Returns:
        Final drained ``/metrics`` JSON payload.
    """
    deadline = time.monotonic() + timeout
    last: dict | None = None
    while time.monotonic() < deadline:
        status, metrics = _http_json(f"{base_url}/metrics", timeout=5.0)
        if status == 200:
            last = metrics
            gw = metrics["gateway"]
            worker = metrics["worker"]
            ps = worker["page_stats"]
            if (
                gw["active_requests"] == 0
                and worker["queued"] == 0
                and worker["prefilling"] == 0
                and worker["decoding"] == 0
                and ps["active_pages"] == 0
                and ps["pending_pages"] == 0
                and ps["in_flight_refs"] == 0
            ):
                assert (
                    ps["active_pages"]
                    + ps["pending_pages"]
                    + ps["cached_pages"]
                    + ps["free_pages"]
                    == ps["total_pages"]
                )
                return metrics
        time.sleep(0.05)
    raise AssertionError(f"gateway/worker did not drain to zero page leaks; last={last}")


def _spawn_python_worker(sock_path: Path, model_name: str) -> subprocess.Popen[str]:
    """Launch a real Python ``ServingWorker`` subprocess using ``page_backend="rust"``.

    Args:
        sock_path: Unix domain socket path for the worker to bind.
        model_name: Model identifier reported in ``Ready`` and ``/health``.

    Returns:
        Running worker ``Popen`` handle.
    """
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    extra_pp = f"{REPO_ROOT / 'src'}{os.pathsep}{REPO_ROOT}"
    env["PYTHONPATH"] = f"{extra_pp}{os.pathsep}{existing_pp}" if existing_pp else extra_pp
    return subprocess.Popen(
        [sys.executable, "-c", _WORKER_SCRIPT, str(sock_path), model_name],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )


def _stop_proc(proc: subprocess.Popen[str] | None) -> None:
    """Terminate a child subprocess cleanly, falling back to SIGKILL if needed.

    Args:
        proc: Optional subprocess handle.
    """
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def test_gateway_external_worker_disconnect_kill_restart_zero_page_leaks():
    """Verify normal request, mid-stream cancel drain, worker SIGKILL/restart reconnect, and zero leaks."""
    gw_bin = _gateway_binary()
    _require_kestrel_core()

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="kestrel-chaos-") as sock_dir:
        sock_path = Path(sock_dir) / "worker.sock"
        port = _free_port()
        base_url = f"http://127.0.0.1:{port}"

        worker1: subprocess.Popen[str] | None = None
        worker2: subprocess.Popen[str] | None = None
        gw_proc: subprocess.Popen[str] | None = None
        try:
            # Start real Python ServingWorker v1 (page_backend="rust") and compiled kestrel-gateway
            # in external-worker auto-reconnect mode.
            worker1 = _spawn_python_worker(sock_path, "kestrel-chaos-v1")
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
                    "2",
                    "--connect-timeout-secs",
                    "0",
                    "--reconnect-initial-ms",
                    "25",
                    "--reconnect-max-ms",
                    "100",
                    "--handshake-timeout-secs",
                    "5",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            # 1. Wait for initial /health 200 OK with v1 worker and verify normal request succeeds.
            health1 = _wait_health_status(base_url, 200, expected_model="kestrel-chaos-v1")
            assert health1["status"] == "ok"

            status, comp1 = _http_json(
                f"{base_url}/v1/chat/completions",
                payload={
                    "messages": [{"role": "user", "content": "1234"}],
                    "max_tokens": 6,
                    "temperature": 0.0,
                    "stream": False,
                },
            )
            assert status == 200, comp1
            assert comp1["model"] == "kestrel-chaos-v1"
            assert comp1["usage"]["completion_tokens"] == 6
            assert comp1["choices"][0]["message"]["content"]
            _wait_zero_page_leaks(base_url)

            # 2. Mid-stream client disconnect: start a long SSE stream, read 1 chunk, then close socket.
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            body = json.dumps(
                {
                    "messages": [{"role": "user", "content": "12345678"}],
                    "max_tokens": 48,
                    "temperature": 0.0,
                    "stream": True,
                }
            )
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=body,
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            assert resp.status == 200
            saw_data_chunk = False
            while True:
                raw_line = resp.readline()
                assert raw_line, "SSE stream ended before first data chunk"
                decoded = raw_line.decode("utf-8", errors="replace").strip()
                if decoded.startswith("data: ") and decoded != "data: [DONE]":
                    saw_data_chunk = True
                    break
            assert saw_data_chunk
            # Abruptly disconnect mid-stream.
            conn.close()

            # Verify gateway cancels cleanly and Rust KV backend drains to zero active/pending/in-flight pages.
            after_cancel = _wait_zero_page_leaks(base_url)
            assert after_cancel["gateway"]["cancelled_requests"] >= 1
            assert after_cancel["worker"]["page_stats"]["active_pages"] == 0
            assert after_cancel["worker"]["page_stats"]["pending_pages"] == 0
            assert after_cancel["worker"]["page_stats"]["in_flight_refs"] == 0

            # 3. Hard-kill (SIGKILL) Python worker1 without restarting kestrel-gateway -> /health flips to 503.
            worker1.kill()
            worker1.wait(timeout=5)
            worker1 = None

            health_down = _wait_health_status(base_url, 503)
            assert health_down["status"] == "unavailable"
            assert gw_proc.poll() is None, "kestrel-gateway must stay running across worker crash"

            down_status, down_body = _http_json(
                f"{base_url}/v1/chat/completions",
                payload={
                    "messages": [{"role": "user", "content": "12"}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                },
            )
            assert down_status == 503, down_body

            # 4. Restart real Python ServingWorker v2 (page_backend="rust") on the SAME UDS path
            # -> /health flips back to 200 OK without restarting kestrel-gateway!
            worker2 = _spawn_python_worker(sock_path, "kestrel-chaos-v2")
            health2 = _wait_health_status(base_url, 200, expected_model="kestrel-chaos-v2")
            assert health2["status"] == "ok"
            assert gw_proc.poll() is None

            # 5. Subsequent completion succeeds on the reconnected worker with zero page leaks.
            status2, comp2 = _http_json(
                f"{base_url}/v1/chat/completions",
                payload={
                    "messages": [{"role": "user", "content": "1234"}],
                    "max_tokens": 6,
                    "temperature": 0.0,
                    "stream": False,
                },
            )
            assert status2 == 200, comp2
            assert comp2["model"] == "kestrel-chaos-v2"
            assert comp2["usage"]["completion_tokens"] == 6
            assert comp2["choices"][0]["message"]["content"]

            final_metrics = _wait_zero_page_leaks(base_url)
            assert final_metrics["connection"]["state"] == "connected"
            assert final_metrics["connection"]["conn_gen"] >= 2
            assert final_metrics["connection"]["reconnect_count"] >= 1
            assert final_metrics["connection"]["disconnect_count"] >= 1
            ps = final_metrics["worker"]["page_stats"]
            assert ps["active_pages"] == 0
            assert ps["pending_pages"] == 0
            assert ps["in_flight_refs"] == 0
        finally:
            _stop_proc(gw_proc)
            _stop_proc(worker1)
            _stop_proc(worker2)
