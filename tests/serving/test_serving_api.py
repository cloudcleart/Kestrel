"""Integration tests for OpenAI-compatible HTTP serving API and Harness->Serving wiring."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import mlx.core as mx
import pytest

from tiny_llm.cli import agent as agent_cli
from tiny_llm.cli import serve as serve_cli
from tiny_llm.harness import (
    AgentLimits,
    ToolPolicy,
    Workspace,
    make_http_chat_generator,
    make_serving_generator,
    run_agent,
)
from tiny_llm.runtime.kv_cache import TinyKvCache
from tiny_llm.serving import ServingEngine, create_http_server


class _DummyCache(TinyKvCache):
    def __init__(self) -> None:
        self.released = 0

    def update_and_fetch(self, key, value, mask_length=None, mask=None):
        return key, value, 1, mask

    def release(self) -> None:
        self.released += 1


class _ScriptedDetokenizer:
    """Maps integer token IDs directly to UTF-8 characters (chr(tok))."""

    def __init__(self, _inner=None) -> None:
        self._chars: list[str] = []

    def add_token(self, token: int) -> None:
        self._chars.append(chr(int(token)))

    def finalize(self) -> None:
        pass

    @property
    def text(self) -> str:
        return "".join(self._chars)


class _ScriptedTokenizer:
    """Tokenizer that tags each chat turn with a unique prompt token ID."""

    eos_token_id = 0

    def __init__(self) -> None:
        self._tokenizer = object()
        self.detokenizer = _ScriptedDetokenizer()

    def apply_chat_template(
        self,
        messages,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        # Distinguish initial user turn vs post-tool-result turn cleanly.
        if any("Tool result:" in m["content"] for m in messages):
            return "TURN2"
        if messages[-1]["content"] == "ping":
            return "PING"
        return "TURN1"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "PING":
            return [1000]
        if text == "TURN1":
            return [2000]
        if text == "TURN2":
            return [3000]
        return [1000]


class _ScriptedServingModel:
    """Deterministic model emitting full JSON strings character-by-character."""

    num_hidden_layers = 1

    def __init__(self) -> None:
        self.created_caches: list[_DummyCache] = []
        self._sequences = {
            1000: [ord(ch) for ch in "pong"] + [0],
            2000: [ord(ch) for ch in '{"tool":"read_file","path":"hello.txt"}'] + [0],
            3000: [ord(ch) for ch in '{"final":"read hello world"}'] + [0],
        }
        # Track active sequence per request cache handle (keyed by prompt tag).
        self._state: dict[int, list[int]] = {}
        self._pos: dict[int, int] = {}

    def create_kv_cache(self) -> list[_DummyCache]:
        cache = _DummyCache()
        self.created_caches.append(cache)
        return [cache]

    def __call__(self, inputs: mx.array, offsets, kv_cache, logits_to_keep: int = 1):
        batch = inputs.shape[0]
        logits = mx.full((batch, 1, 128), -20.0, dtype=mx.float32)

        layer_cache = kv_cache[0]
        # Single-request prefill vs batched decode slots.
        if hasattr(layer_cache, "kv_caches"):
            slot_caches = layer_cache.kv_caches
        else:
            slot_caches = [layer_cache]

        for row, cache in enumerate(slot_caches):
            if cache is None:
                continue
            key = id(cache)
            first_tok = int(inputs[row, 0].item())
            if first_tok in self._sequences and key not in self._state:
                self._state[key] = self._sequences[first_tok]
                self._pos[key] = 0
            seq = self._state.get(key, [0])
            idx = self._pos.get(key, 0)
            next_tok = seq[idx] if idx < len(seq) else 0
            self._pos[key] = idx + 1
            logits[row, 0, next_tok] = 20.0
        return logits


def _start_test_server(engine: ServingEngine):
    server = create_http_server(engine, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, thread, f"http://{host}:{port}"


def test_http_health_models_chat_and_sse_streaming():
    model = _ScriptedServingModel()
    engine = ServingEngine(
        model, _ScriptedTokenizer(), max_batch_size=2, model_name="qwen3-test"
    )
    server, thread, base_url = _start_test_server(engine)
    try:
        with urllib.request.urlopen(f"{base_url}/health") as resp:
            assert resp.status == 200
            assert json.loads(resp.read()) == {"status": "ok", "model": "qwen3-test"}

        with urllib.request.urlopen(f"{base_url}/v1/models") as resp:
            payload = json.loads(resp.read())
            assert payload["object"] == "list"
            assert payload["data"][0]["id"] == "qwen3-test"

        # Non-streaming chat completion.
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(
                {"messages": [{"role": "user", "content": "ping"}], "max_tokens": 16}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            body = json.loads(resp.read())
            assert body["object"] == "chat.completion"
            assert body["choices"][0]["message"] == {
                "role": "assistant",
                "content": "pong",
            }
            assert body["choices"][0]["finish_reason"] == "stop"
            assert body["usage"] == {
                "prompt_tokens": 1,
                "completion_tokens": 4,
                "total_tokens": 5,
            }

        # Streaming SSE chat completion.
        stream_req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps(
                {
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 16,
                    "stream": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(stream_req) as resp:
            assert "text/event-stream" in resp.headers["Content-Type"]
            raw_lines = [
                line.decode("utf-8").strip()
                for line in resp.readlines()
                if line.decode("utf-8").strip()
            ]
        assert raw_lines[-1] == "data: [DONE]"
        chunks = [
            json.loads(line.removeprefix("data: "))
            for line in raw_lines[:-1]
            if line.startswith("data: ")
        ]
        assembled = "".join(
            c["choices"][0]["delta"].get("content", "") for c in chunks
        )
        assert assembled == "pong"
        assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

        # Error handling: 400 on invalid payload, 404 on unknown path.
        bad_req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=json.dumps({"messages": []}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req)
        assert exc_info.value.code == 400

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base_url}/v1/unknown")
        assert exc_info.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        engine.close()

    assert all(cache.released == 1 for cache in model.created_caches)


def test_harness_end_to_end_via_in_process_and_http_serving(tmp_path: Path):
    (tmp_path / "hello.txt").write_text("hello world\n", encoding="utf-8")

    # 1. In-process Harness -> ServingEngine.
    model_local = _ScriptedServingModel()
    with ServingEngine(
        model_local, _ScriptedTokenizer(), max_batch_size=2, model_name="qwen3-test"
    ) as engine:
        workspace = Workspace(ToolPolicy(tmp_path))
        gen = make_serving_generator(engine, max_tokens=64)
        run = run_agent("read hello.txt", gen, workspace, AgentLimits(max_steps=4))
        assert run.completed is True
        assert run.final == "read hello world"
        assert len(run.events) == 2
        assert run.events[0].result == "hello world\n"
    assert all(cache.released == 1 for cache in model_local.created_caches)

    # 2. Over-HTTP Harness -> OpenAI HTTP API -> ServingEngine.
    model_http = _ScriptedServingModel()
    engine_http = ServingEngine(
        model_http, _ScriptedTokenizer(), max_batch_size=2, model_name="qwen3-test"
    )
    server, thread, base_url = _start_test_server(engine_http)
    try:
        workspace = Workspace(ToolPolicy(tmp_path))
        gen = make_http_chat_generator(base_url, model="qwen3-test", max_tokens=64)
        run = run_agent("read hello.txt", gen, workspace, AgentLimits(max_steps=4))
        assert run.completed is True
        assert run.final == "read hello world"
        assert len(run.events) == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        engine_http.close()
    assert all(cache.released == 1 for cache in model_http.created_caches)


def test_serve_and_agent_cli_parsers(tmp_path: Path):
    serve_args = serve_cli.build_parser().parse_args(
        ["--model", "qwen3-4b", "--port", "9000", "--max-batch-size", "4"]
    )
    assert serve_args.model == "qwen3-4b"
    assert serve_args.port == 9000
    assert serve_args.max_batch_size == 4

    agent_args = agent_cli.build_parser().parse_args(
        [
            "--root",
            str(tmp_path),
            "--backend",
            "tiny_llm",
            "--server-url",
            "http://127.0.0.1:9000",
            "inspect",
        ]
    )
    assert agent_args.backend == "tiny_llm"
    assert agent_args.server_url == "http://127.0.0.1:9000"
