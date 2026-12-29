"""Cross-language differential, SHA-256 parity, PyO3, and 3-process E2E verification."""

from __future__ import annotations

import glob
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request

import pytest

from tests.serving.test_serving_api import _ScriptedServingModel, _ScriptedTokenizer
from tiny_llm import harness
from tiny_llm.serving import SamplingParams, ServingEngine, ServingWorker

REPO_ROOT = Path(__file__).resolve().parents[2]


def _binary(name: str) -> Path:
    for profile in ("release", "debug"):
        p = REPO_ROOT / "target" / profile / name
        if p.exists():
            return p
    pytest.skip(f"{name} binary not built")


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _wait_health(base_url: str, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while True:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=1) as resp:
                if resp.status == 200:
                    return
        except Exception:
            if time.time() > deadline:
                raise
            time.sleep(0.03)


def _find_qwen3_snapshot() -> Path | None:
    matches = glob.glob(
        str(
            Path.home()
            / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B-MLX-4bit/snapshots/*"
        )
    )
    for m in matches:
        p = Path(m)
        if (p / "tokenizer.json").exists() and (p / "tokenizer_config.json").exists():
            return p
    return None


def test_pyo3_kestrel_core_allocator_and_prefix_trie_parity():
    """Verify compiled PyO3 `kestrel_core.so` matches Python allocator & prefix trie semantics."""
    so_path = REPO_ROOT / "target" / "release" / "kestrel_core.so"
    if not so_path.exists():
        pytest.skip("kestrel_core.so not built")

    spec = importlib.util.spec_from_file_location("kestrel_core", so_path)
    assert spec is not None and spec.loader is not None
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)

    alloc = core.PageAllocator(page_size=128, max_pages=12)
    p0, g0 = alloc.allocate_page()
    p1, g1 = alloc.allocate_page()
    assert (p0, g0) == (0, 1) and (p1, g1) == (1, 1)
    alloc.capacity = alloc.plan_capacity(2, 12, False)
    assert alloc.capacity == 4

    # On-demand prefix target clamping: 9 pages with target 12 clamps 16 -> 12.
    alloc.capacity = 8
    assert alloc.plan_capacity(9, 12, False) == 12

    # Deferred reclamation while GPU in-flight.
    alloc.pin_in_flight([p0])
    assert alloc.drop_lease(p0, g0) is False
    st = alloc.page_stats()
    assert st["pending_pages"] == 1 and st["active_pages"] == 1
    assert st["in_flight_refs"] == 1
    assert (
        st["active_pages"] + st["pending_pages"] + st["cached_pages"] + st["free_pages"]
        == st["total_pages"]
    )
    # Next allocation skips pending p0.
    p2, _ = alloc.allocate_page()
    assert p2 == 2
    assert alloc.unpin_in_flight([p0]) == [p0]
    assert alloc.page_stats()["pending_pages"] == 0

    # PrefixTrie parity: exact boundary, LRU order, in-flight eviction protection.
    trie = core.PrefixTrie(2, 2)
    n1, ev = trie.publish_block(None, [1, 2], 0, 1)
    assert n1 is not None and ev == []
    n2, ev = trie.publish_block(None, [3, 4], 1, 1)
    assert n2 is not None and ev == []
    trie.unpin(n1)
    trie.unpin(n2)
    assert trie.attach([1, 2]) == []  # Leave final token uncached.
    assert trie.attach([1, 2, 9]) == [(n1, 0)]
    trie.unpin(n1)
    # Protect page 1 while in-flight -> evicts page 0 instead.
    n3, ev = trie.publish_block(None, [5, 6], 2, 1, {1: 1})
    assert n3 is not None and ev == [(0, 1)]
    trie.unpin(n3)
    assert len(trie.clear()) == 2 and len(trie) == 0


def test_three_process_agent_gateway_worker_and_sha256_parity(tmp_path: Path):
    """Run Rust kestrel-agent -> Rust kestrel-gateway -> Python ServingWorker E2E
    and prove bit-for-bit SHA-256 Receipt & Checkpoint parity with Python harness.
    """
    gw_bin = _binary("kestrel-gateway")
    agent_bin = _binary("kestrel-agent")

    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    (ws_dir / "hello.txt").write_text("hello world\n", encoding="utf-8")

    # Scripted 4-step tool loop: read_file -> edit_file -> run_command -> final.
    class _LoopTokenizer(_ScriptedTokenizer):
        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        ):
            tool_results = sum(
                1 for m in messages if m["role"] == "user" and "Tool result:" in m["content"]
            )
            return f"STEP{tool_results}"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [{"STEP0": 2000, "STEP1": 2001, "STEP2": 2002, "STEP3": 2003}.get(text, 2003)]

    class _LoopModel(_ScriptedServingModel):
        def __init__(self) -> None:
            super().__init__()
            self._sequences = {
                2000: [ord(c) for c in '{"tool":"read_file","path":"hello.txt"}'] + [0],
                2001: [
                    ord(c)
                    for c in '{"tool":"edit_file","path":"hello.txt","old":"world","new":"rust"}'
                ]
                + [0],
                2002: [ord(c) for c in '{"tool":"run_command","argv":["/bin/echo","ok"]}'] + [0],
                2003: [ord(c) for c in '{"final":"updated hello.txt and echoed ok"}'] + [0],
            }

    model = _LoopModel()
    with ServingEngine(
        model, _LoopTokenizer(), max_batch_size=2, max_seq_len=128, model_name="qwen3-e2e"
    ) as engine:
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="kestrel-3p-") as sock_dir:
            sock_path = Path(sock_dir) / "worker.sock"
            worker = ServingWorker(engine, sock_path)
            worker.start()
            w_thread = threading.Thread(
                target=worker.serve_forever, kwargs={"idle_timeout": 0.005}, daemon=True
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
                    "2",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            base_url = f"http://127.0.0.1:{port}"
            try:
                _wait_health(base_url)
                cp_out = tmp_path / "rust_checkpoint.json"
                proc = subprocess.run(
                    [
                        str(agent_bin),
                        "--root",
                        str(ws_dir),
                        "--server-url",
                        base_url,
                        "--model",
                        "qwen3-e2e",
                        "--stream",
                        "--allow-writes",
                        "--allow-command",
                        "/bin/echo ok",
                        "--receipt-log",
                        "receipts.jsonl",
                        "--checkpoint-out",
                        str(cp_out),
                        "--yes",
                        "--json",
                        "update hello.txt and verify",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                assert proc.returncode == 0, proc.stderr
                run_json = json.loads(proc.stdout)
                assert run_json["completed"] is True
                assert run_json["final_answer"] == "updated hello.txt and echoed ok"
                assert run_json["modified_files"] == ["hello.txt"]
                assert (ws_dir / "hello.txt").read_text(encoding="utf-8") == "hello rust\n"

                # Cross-language SHA-256 Receipt Parity: Python ReceiptStore verifies Rust's JSONL!
                py_store = harness.ReceiptStore(ws_dir / "receipts.jsonl")
                r1 = py_store.get("call-1")
                r2 = py_store.get("call-2")
                assert r1 is not None and r1.tool == "edit_file" and r1.changed_artifacts == ("hello.txt",)
                assert r2 is not None and r2.tool == "run_command" and r2.exit_state == "ok"

                # Cross-language SHA-256 Checkpoint Parity:
                # Create a checkpoint in Python harness and resume it with Rust `kestrel-agent --resume`!
                py_msgs = [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "STEP3"},
                    {"role": "assistant", "content": '{"tool":"read_file","path":"hello.txt"}'},
                    {"role": "user", "content": "Tool result:\nhello rust\n"},
                    {"role": "assistant", "content": '{"tool":"edit_file","path":"hello.txt","old":"a","new":"b"}'},
                    {"role": "user", "content": "Tool result:\nok"},
                    {"role": "assistant", "content": '{"tool":"run_command","argv":["/bin/echo","ok"]}'},
                    {"role": "user", "content": "Tool result:\nstatus: 0\noutput:\nok\n"},
                ]
                py_model_cp = harness.ModelCheckpoint(
                    conversation_position=len(py_msgs),
                    response_index=3,
                    cached_token_ids=(1, 2),
                    layer_offsets=(2, 2),
                )
                py_cp = harness.create_checkpoint("resumed task", py_msgs, py_model_cp)
                py_cp_path = tmp_path / "py_checkpoint.json"
                py_cp_path.write_text(
                    json.dumps(
                        {
                            "checkpoint_id": py_cp.checkpoint_id,
                            "task": py_cp.task,
                            "messages": [list(m) for m in py_cp.messages],
                            "model": {
                                "conversation_position": py_cp.model.conversation_position,
                                "response_index": py_cp.model.response_index,
                                "cached_token_ids": list(py_cp.model.cached_token_ids),
                                "layer_offsets": list(py_cp.model.layer_offsets),
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                resumed = subprocess.run(
                    [
                        str(agent_bin),
                        "--root",
                        str(ws_dir),
                        "--server-url",
                        base_url,
                        "--model",
                        "qwen3-e2e",
                        "--resume",
                        str(py_cp_path),
                        "--yes",
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                assert resumed.returncode == 0, resumed.stderr
                assert json.loads(resumed.stdout)["completed"] is True
            finally:
                gw_proc.terminate()
                try:
                    gw_proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    gw_proc.kill()
                worker.stop()
                w_thread.join(timeout=2)


def test_rust_gateway_tokenizer_dir_matches_qwen3_token_ids_and_output():
    """Verify Rust `minijinja` + `tokenizers` produces identical token IDs and SSE text
    to Python `mlx_lm` / HF tokenizer on the real Qwen3-0.6B-MLX-4bit model.
    """
    snapshot = _find_qwen3_snapshot()
    if snapshot is None:
        pytest.skip("local Qwen3-0.6B-MLX-4bit snapshot not present")
    gw_bin = _binary("kestrel-gateway")

    import mlx.core as mx
    from benchmarks.adapters import create_adapter
    from tiny_llm.models.qwen3.paged_model import Qwen3PagedModel

    adapter = create_adapter("kestrel-paged")
    adapter.load_model("Qwen/Qwen3-0.6B-MLX-4bit", offline=True)
    try:
        weights = adapter._model.mlx_model
        tokenizer = adapter.tokenizer

        conversations = [
            (
                [{"role": "user", "content": "Explain paged KV cache in one sentence."}],
                False,
            ),
            (
                [
                    {"role": "system", "content": "Answer concisely in Chinese."},
                    {"role": "user", "content": "你好，介绍一下 Rust。"},
                    {"role": "assistant", "content": "Rust 是一门注重安全与性能的系统编程语言。"},
                    {"role": "user", "content": "它为什么适合写推理网关？"},
                ],
                False,
            ),
            (
                [{"role": "user", "content": "2 + 2 = ?"}],
                True,
            ),
        ]

        model = Qwen3PagedModel(weights, unified_pages=True)
        warm = model.create_kv_cache()
        model(mx.array([[1]], dtype=mx.int32), 0, warm, logits_to_keep=1)
        for c in warm:
            c.release()

        observed_prompt_tokens: list[list[int]] = []

        class _RecordingWorker(ServingWorker):
            def _handle_submit(self, conn, frame):
                assert frame.get("messages") is None, "Gateway must send pre-tokenized prompt_tokens"
                assert frame.get("prompt_tokens") is not None
                observed_prompt_tokens.append(list(frame["prompt_tokens"]))
                super()._handle_submit(conn, frame)

        with ServingEngine(
            model,
            tokenizer,
            max_batch_size=2,
            max_seq_len=512,
            prefill_step=128,
            grouped_sampling=True,
            model_name="qwen3-0.6b",
        ) as engine:
            expected_results = []
            expected_ids = []
            for msgs, thinking in conversations:
                rendered = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
                )
                expected_ids.append(tokenizer.encode(rendered, add_special_tokens=False))
                expected_results.append(
                    engine.generate_chat(
                        msgs, SamplingParams(max_tokens=12), enable_thinking=thinking
                    ).text
                )

            with tempfile.TemporaryDirectory(dir="/tmp", prefix="kestrel-tok-") as sock_dir:
                sock_path = Path(sock_dir) / "worker.sock"
                worker = _RecordingWorker(engine, sock_path)
                worker.start()
                w_thread = threading.Thread(
                    target=worker.serve_forever, kwargs={"idle_timeout": 0.003}, daemon=True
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
                        "--tokenizer-dir",
                        str(snapshot),
                        "--stream-window",
                        "4",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                base_url = f"http://127.0.0.1:{port}"
                try:
                    _wait_health(base_url)
                    for idx, (msgs, thinking) in enumerate(conversations):
                        req = urllib.request.Request(
                            f"{base_url}/v1/chat/completions",
                            data=json.dumps(
                                {
                                    "messages": msgs,
                                    "max_tokens": 12,
                                    "temperature": 0.0,
                                    "enable_thinking": thinking,
                                    "stream": True,
                                }
                            ).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        parts = []
                        with urllib.request.urlopen(req, timeout=20) as resp:
                            for raw in resp:
                                line = raw.decode("utf-8").strip()
                                if not line.startswith("data: "):
                                    continue
                                payload = line.removeprefix("data: ")
                                if payload == "[DONE]":
                                    break
                                chunk = json.loads(payload)
                                parts.append(chunk["choices"][0]["delta"].get("content", ""))
                        assert observed_prompt_tokens[idx] == expected_ids[idx]
                        assert "".join(parts) == expected_results[idx]
                finally:
                    gw_proc.terminate()
                    try:
                        gw_proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        gw_proc.kill()
                    worker.stop()
                    w_thread.join(timeout=2)
    finally:
        adapter.cleanup()
