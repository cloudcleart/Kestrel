"""UDS IPC framing, Python GPU worker, and Rust kestrel-gateway end-to-end tests."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import threading
import time
from unittest.mock import Mock
import urllib.error
import urllib.request

import mlx.core as mx
import pytest

from tests.serving.test_scheduling_and_backpressure import (
    _ByteTokenizer,
    _DigitTokenizer,
    _ScriptedBatchModel,
    _paged_model,
)
from tiny_llm.serving import SamplingParams, ServingEngine
from tiny_llm.serving.worker import (
    MAX_FRAME_BYTES,
    PROTOCOL_VERSION,
    ProtocolError,
    ServingWorker,
    encode_frame,
    pop_frame,
)


def _send(sock: socket.socket, payload: dict) -> None:
    sock.sendall(encode_frame(payload))


def _recv(sock: socket.socket, buf: bytearray, timeout: float = 5.0) -> dict:
    sock.settimeout(timeout)
    while True:
        frame = pop_frame(buf)
        if frame is not None:
            return frame
        chunk = sock.recv(4096)
        if not chunk:
            raise EOFError("worker closed connection")
        buf.extend(chunk)


def _start_worker_thread(engine: ServingEngine):
    tmpdir = tempfile.TemporaryDirectory(dir="/tmp", prefix="kestrel-w-")
    sock_path = Path(tmpdir.name) / "worker.sock"
    worker = ServingWorker(engine, sock_path)
    worker.start()
    thread = threading.Thread(
        target=worker.serve_forever, kwargs={"idle_timeout": 0.005}, daemon=True
    )
    thread.start()
    return worker, thread, sock_path, tmpdir


def test_frame_codec_handles_split_sticky_empty_and_oversized_frames():
    f1 = encode_frame({"type": "ping", "nonce": 1})
    f2 = encode_frame({"type": "ping", "nonce": 2})
    wire = f1 + f2

    buf = bytearray()
    out = []
    for i in range(0, len(wire), 3):
        buf.extend(wire[i : i + 3])
        while (msg := pop_frame(buf)) is not None:
            out.append(msg)
    assert out == [{"type": "ping", "nonce": 1}, {"type": "ping", "nonce": 2}]

    with pytest.raises(ProtocolError, match="zero-length"):
        pop_frame(bytearray(struct.pack(">I", 0)))
    with pytest.raises(ProtocolError, match="exceeds max"):
        pop_frame(bytearray(struct.pack(">I", MAX_FRAME_BYTES + 1)))


class _DecodingDetokenizer:
    """Route every generated token through the test tokenizer's decode spy."""

    def __init__(self, tokenizer):
        """Initialize an independent output buffer.

        Args:
            tokenizer: Tokenizer shared by every request in the worker.
        """
        self.tokenizer = tokenizer
        self.text = ""

    def add_token(self, token_id):
        """Append one decoded token.

        Args:
            token_id: Sampled ID to render.
        """
        self.text += self.tokenizer.decode(token_id)


@pytest.mark.parametrize(
    "prompt, stops, limit, expected_ids, expected_text, reason",
    [
        ({"prompt_tokens": [10, 11]}, [], 2, [1, 2], ["", ""], "length"),
        ({"prompt_tokens": [10, 11]}, [], 8, [1, 2, 3], ["", "", ""], "stop"),
        ({"prompt": "hi"}, [], 8, [1, 2, 3], ["a", "ST", "OP"], "stop"),
        ({"prompt": "hi"}, ["STOP"], 3, [1, 2], ["a", ""], "stop"),
        ({"prompt_tokens": [10, 11]}, ["STOP"], 3, [1, 2], ["a", ""], "stop"),
    ],
)
def test_worker_detokenization_and_usage(
    prompt, stops, limit, expected_ids, expected_text, reason
):
    """Check decoding, stop holdback, and usage on every IPC frame.

    Args:
        prompt: Raw or tokenized submit fields.
        stops: Worker-side stop strings.
        limit: Maximum generated tokens.
        expected_ids: Confirmed IDs, excluding EOS and stop triggers.
        expected_text: Expected per-token text deltas.
        reason: Expected terminal reason.
    """
    model = _ScriptedBatchModel({10: [1, 2, 3, 999]})
    tokenizer = _ByteTokenizer({}, {"hi": [10, 11]})
    tokenizer.decode = Mock(side_effect={1: "a", 2: "ST", 3: "OP"}.__getitem__)
    tokenizer._tokenizer = tokenizer
    tokenizer.detokenizer = _DecodingDetokenizer(tokenizer)
    with ServingEngine(model, tokenizer, max_seq_len=16) as engine:
        worker, thread, path, tmpdir = _start_worker_thread(engine)
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.connect(str(path))
                buf = bytearray()
                _send(
                    sock,
                    {"type": "hello", "protocol_version": PROTOCOL_VERSION, "conn_gen": 1},
                )
                assert _recv(sock, buf)["type"] == "ready"
                _send(
                    sock,
                    {
                        "type": "submit",
                        "conn_gen": 1,
                        "request_id": "r",
                        "stop": stops,
                        "max_tokens": limit,
                        **prompt,
                    },
                )
                for seq, token_id in enumerate(expected_ids, 1):
                    frame = _recv(sock, buf)
                    assert frame["type"] == "token"
                    assert frame["seq"] == frame["completion_tokens"] == seq
                    assert frame["prompt_tokens"] == 2
                    assert frame["token_id"] == token_id
                    assert frame["text"] == expected_text[seq - 1]
                final = _recv(sock, buf)
                assert final["type"] == "finished"
                assert final["seq"] == len(expected_ids) + 1
                assert final["finish_reason"] == reason
                assert final["prompt_tokens"] == 2
                assert final["completion_tokens"] == len(expected_ids)
                assert final["final_text"] == ""
                if "prompt_tokens" in prompt and not stops:
                    tokenizer.decode.assert_not_called()
                else:
                    assert tokenizer.decode.call_count == 3
        finally:
            worker.stop()
            thread.join(timeout=2)
            tmpdir.cleanup()
            assert not thread.is_alive()


def test_worker_handshake_ack_window_cancel_and_disconnect_cleanup():
    model = _paged_model(page_size=4)
    # Materialize lazy synthetic weights on the creating thread before handing to worker thread.
    warm = model.create_kv_cache()
    model(mx.array([[1]], dtype=mx.int32), 0, warm, logits_to_keep=1)
    for c in warm:
        c.release()
    with ServingEngine(
        model,
        _DigitTokenizer(),
        max_batch_size=4,
        max_seq_len=32,
        prefill_step=4,
        prefix_cache_pages=4,
        prefetch=True,
        grouped_sampling=True,
        model_name="qwen3-tiny-uds",
    ) as engine:
        worker, thread, sock_path, tmpdir = _start_worker_thread(engine)
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(str(sock_path))
            rx = bytearray()

            _send(sock, {"type": "hello", "protocol_version": PROTOCOL_VERSION, "conn_gen": 1})
            ready = _recv(sock, rx)
            assert ready["type"] == "ready"
            assert ready["model_name"] == "qwen3-tiny-uds"
            assert ready["unified_pages"] is True
            assert ready["prefix_cache_pages"] == 4

            _send(sock, {"type": "ping", "nonce": 42})
            assert _recv(sock, rx) == {"type": "pong", "nonce": 42}

            # Submit with stream_window=1: should emit 1 token then pause until Ack.
            _send(
                sock,
                {
                    "type": "submit",
                    "conn_gen": 1,
                    "request_id": "r1",
                    "prompt": "12",
                    "max_tokens": 4,
                    "stream_window": 1,
                },
            )
            t1 = _recv(sock, rx)
            assert t1["type"] == "token" and t1["request_id"] == "r1" and t1["seq"] == 1

            # Duplicate Ack(1) must be idempotent and advance only 1 token.
            _send(sock, {"type": "ack", "conn_gen": 1, "request_id": "r1", "ack_seq": 1})
            _send(sock, {"type": "ack", "conn_gen": 1, "request_id": "r1", "ack_seq": 1})
            t2 = _recv(sock, rx)
            assert t2["type"] == "token" and t2["seq"] == 2

            # Cancel r1 immediately and verify worker drains pages cleanly.
            _send(sock, {"type": "cancel", "conn_gen": 1, "request_id": "r1", "reason": "stop"})
            # Wait briefly for worker loop to drain in-flight step if any.
            time.sleep(0.05)
            _send(sock, {"type": "get_stats"})
            stats = _recv(sock, rx)
            assert stats["type"] == "stats"
            assert stats["page_stats"]["active_pages"] == 0
            assert stats["page_stats"]["pending_pages"] == 0

            # Submit a second request then abruptly close the socket to test disconnect cleanup.
            _send(
                sock,
                {
                    "type": "submit",
                    "conn_gen": 1,
                    "request_id": "r2",
                    "prompt": "34",
                    "max_tokens": 12,
                    "stream_window": 1,
                },
            )
            _ = _recv(sock, rx)
            sock.close()
            time.sleep(0.08)

            # Reconnect with a new conn_gen and verify zero active/pending pages.
            sock2 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock2.connect(str(sock_path))
            rx2 = bytearray()
            _send(sock2, {"type": "hello", "protocol_version": PROTOCOL_VERSION, "conn_gen": 2})
            assert _recv(sock2, rx2)["type"] == "ready"
            _send(sock2, {"type": "get_stats"})
            stats2 = _recv(sock2, rx2)
            assert stats2["page_stats"]["active_pages"] == 0
            assert stats2["page_stats"]["pending_pages"] == 0
            assert stats2["page_stats"]["in_flight_refs"] == 0
            sock2.close()
        finally:
            worker.stop()
            thread.join(timeout=2)
            tmpdir.cleanup()


def test_worker_eight_concurrent_streams_cancel_one_matches_baseline():
    model = _paged_model(page_size=4)
    tok = _DigitTokenizer()
    prompts = [f"{i}{i + 1}" for i in range(1, 9)]
    params = SamplingParams(max_tokens=5)

    with ServingEngine(
        model, tok, max_batch_size=4, max_seq_len=32, prefill_step=4, prefetch=True
    ) as ref_engine:
        expected = {p: ref_engine.generate(p, params).text for p in prompts}

    with ServingEngine(
        model,
        tok,
        max_batch_size=4,
        max_seq_len=32,
        prefill_step=4,
        prefetch=True,
        grouped_sampling=True,
    ) as engine:
        worker, thread, sock_path, tmpdir = _start_worker_thread(engine)
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(str(sock_path))
            rx = bytearray()
            _send(sock, {"type": "hello", "protocol_version": PROTOCOL_VERSION, "conn_gen": 1})
            assert _recv(sock, rx)["type"] == "ready"

            for idx, prompt in enumerate(prompts):
                _send(
                    sock,
                    {
                        "type": "submit",
                        "conn_gen": 1,
                        "request_id": f"s-{idx}",
                        "prompt": prompt,
                        "max_tokens": 5,
                        "stream_window": 2,
                    },
                )

            texts: dict[str, list[str]] = {f"s-{i}": [] for i in range(8)}
            done: set[str] = set()
            cancelled_three = False
            while len(done) < 7:
                msg = _recv(sock, rx)
                rid = msg.get("request_id")
                if msg["type"] == "token":
                    texts[rid].append(msg["text"])
                    if rid == "s-3" and not cancelled_three:
                        cancelled_three = True
                        _send(
                            sock,
                            {
                                "type": "cancel",
                                "conn_gen": 1,
                                "request_id": "s-3",
                                "reason": "client_cancelled",
                            },
                        )
                    else:
                        _send(
                            sock,
                            {
                                "type": "ack",
                                "conn_gen": 1,
                                "request_id": rid,
                                "ack_seq": msg["seq"],
                            },
                        )
                elif msg["type"] == "finished":
                    texts[rid].append(msg["final_text"])
                    if rid != "s-3":
                        done.add(rid)

            for idx, prompt in enumerate(prompts):
                if idx == 3:
                    continue
                assert "".join(texts[f"s-{idx}"]) == expected[prompt]
            sock.close()
        finally:
            worker.stop()
            thread.join(timeout=2)
            tmpdir.cleanup()

    stats = model.page_coordinator.page_stats()
    assert stats["active_pages"] == 0 and stats["pending_pages"] == 0


def test_rust_gateway_end_to_end_against_python_worker():
    """Run the compiled Rust `kestrel-gateway` binary over UDS to Python `ServingWorker`."""
    repo_root = Path(__file__).resolve().parents[2]
    gw_bin = None
    for profile in ("release", "debug"):
        candidate = repo_root / "target" / profile / "kestrel-gateway"
        if candidate.exists():
            gw_bin = candidate
            break
    if gw_bin is None:
        pytest.skip("kestrel-gateway binary not built yet (run cargo build --workspace)")

    vocab = {1: b"p", 2: b"o", 3: b"n", 4: b"g", 5: b"S", 6: b"T", 7: b"O", 8: b"P"}
    prompts = {"chat:ping": [10], "chat:stop": [20]}
    sequences = {
        10: [1, 2, 3, 4, 999],
        20: [1, 5, 6, 7, 8, 4, 999],
    }

    class _ChatByteTokenizer(_ByteTokenizer):
        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        ):
            return "chat:" + messages[-1]["content"]

    model = _ScriptedBatchModel(sequences)
    tok = _ChatByteTokenizer(vocab, prompts)
    with ServingEngine(
        model, tok, max_batch_size=4, max_seq_len=32, model_name="qwen3-rust-e2e"
    ) as engine:
        worker, thread, sock_path, tmpdir = _start_worker_thread(engine)
        # Pick an ephemeral localhost port for the Rust gateway.
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()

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
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        base_url = f"http://127.0.0.1:{port}"
        try:
            # Wait for /health to come online.
            deadline = time.time() + 10.0
            while True:
                try:
                    with urllib.request.urlopen(f"{base_url}/health", timeout=1) as resp:
                        assert json.loads(resp.read()) == {
                            "status": "ok",
                            "model": "qwen3-rust-e2e",
                        }
                        break
                except Exception:
                    if time.time() > deadline:
                        raise
                    time.sleep(0.05)

            # 1. Non-streaming JSON completion.
            req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=json.dumps(
                    {"messages": [{"role": "user", "content": "ping"}], "max_tokens": 16}
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                body = json.loads(resp.read())
                assert body["choices"][0]["message"]["content"] == "pong"
                assert body["choices"][0]["finish_reason"] == "stop"
                assert body["usage"]["completion_tokens"] == 4

            # 2. Stop sequence handled in Rust gateway (excludes triggering token from usage).
            stop_req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=json.dumps(
                    {
                        "messages": [{"role": "user", "content": "stop"}],
                        "stop": ["STOP"],
                        "max_tokens": 16,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(stop_req, timeout=5) as resp:
                body = json.loads(resp.read())
                assert body["choices"][0]["message"]["content"] == "p"
                assert body["choices"][0]["finish_reason"] == "stop"
                assert body["usage"]["completion_tokens"] == 4

            # 3. SSE streaming through Rust gateway -> Python worker.
            sse_req = urllib.request.Request(
                f"{base_url}/v1/chat/completions",
                data=json.dumps(
                    {
                        "messages": [{"role": "user", "content": "ping"}],
                        "stream": True,
                        "max_tokens": 16,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(sse_req, timeout=5) as resp:
                assert "text/event-stream" in resp.headers["Content-Type"]
                lines = [
                    line.decode("utf-8").strip()
                    for line in resp.readlines()
                    if line.decode("utf-8").strip()
                ]
            assert lines[-1] == "data: [DONE]"
            chunks = [
                json.loads(line.removeprefix("data: "))
                for line in lines[:-1]
                if line.startswith("data: ")
            ]
            assert (
                "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
                == "pong"
            )
            assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
            assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

            # 4. /metrics reports gateway + worker stats.
            with urllib.request.urlopen(f"{base_url}/metrics", timeout=5) as resp:
                metrics = json.loads(resp.read())
                assert metrics["gateway"]["completed_requests"] == 3
                assert metrics["worker"]["decoding"] == 0
        finally:
            gw_proc.terminate()
            try:
                gw_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                gw_proc.kill()
            worker.stop()
            thread.join(timeout=2)
            tmpdir.cleanup()
    assert all(c.released == 1 for c in model.created_caches)


def test_worker_same_batch_submit_cancel_coalescing_and_decode_error_recovery():
    """Same-batch Submit+Cancel must not leak requests, and decode errors must notify clients."""
    model = _paged_model(page_size=4)
    warm = model.create_kv_cache()
    model(mx.array([[1]], dtype=mx.int32), 0, warm, logits_to_keep=1)
    for c in warm:
        c.release()

    with ServingEngine(
        model,
        _DigitTokenizer(),
        max_batch_size=2,
        max_seq_len=32,
        prefill_step=4,
        model_name="qwen3-edge",
    ) as engine:
        worker, thread, sock_path, tmpdir = _start_worker_thread(engine)
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(str(sock_path))
            rx = bytearray()
            _send(sock, {"type": "hello", "protocol_version": PROTOCOL_VERSION, "conn_gen": 1})
            assert _recv(sock, rx)["type"] == "ready"

            # Send Submit(r-cancel) + Cancel(r-cancel) + Ping in one contiguous write
            # so the worker receives them in the same recv() batch.
            wire = (
                encode_frame(
                    {
                        "type": "submit",
                        "conn_gen": 1,
                        "request_id": "r-cancel",
                        "prompt": "12",
                        "max_tokens": 8,
                    }
                )
                + encode_frame(
                    {
                        "type": "cancel",
                        "conn_gen": 1,
                        "request_id": "r-cancel",
                        "reason": "client_cancelled",
                    }
                )
                + encode_frame({"type": "ping", "nonce": 7})
            )
            sock.sendall(wire)
            assert _recv(sock, rx) == {"type": "pong", "nonce": 7}
            time.sleep(0.05)

            _send(sock, {"type": "get_stats"})
            stats = _recv(sock, rx)
            assert stats["queued"] == 0
            assert stats["prefilling"] == 0
            assert stats["decoding"] == 0
            assert stats["page_stats"]["active_pages"] == 0

            # Simulate a decode-stage exception from engine.step() and verify the worker
            # fails the active request cleanly instead of spinning infinitely.
            original_step = engine.step
            calls = {"n": 0}

            def _boom_on_decode():
                calls["n"] += 1
                if calls["n"] >= 2 and engine._pending_prefill is None:
                    raise RuntimeError("injected decode failure")
                return original_step()

            engine.step = _boom_on_decode  # type: ignore[method-assign]
            _send(
                sock,
                {
                    "type": "submit",
                    "conn_gen": 1,
                    "request_id": "r-boom",
                    "prompt": "12",
                    "max_tokens": 6,
                },
            )
            events = []
            while True:
                msg = _recv(sock, rx)
                events.append(msg)
                if msg["type"] in {"error", "finished"}:
                    break
            assert events[-1]["type"] == "error"
            assert events[-1]["request_id"] == "r-boom"
            assert events[-1]["code"] == "internal_error"

            _send(sock, {"type": "get_stats"})
            stats_after = _recv(sock, rx)
            assert stats_after["decoding"] == 0
            assert stats_after["page_stats"]["active_pages"] == 0
            sock.close()
        finally:
            worker.stop()
            thread.join(timeout=2)
            tmpdir.cleanup()
