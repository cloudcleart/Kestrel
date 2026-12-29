"""Cross-language Python <-> Rust harness receipt, checkpoint, and recovery tests."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import threading
from typing import Any

import pytest

from tiny_llm import harness

REPO_ROOT = Path(__file__).resolve().parents[2]


def _agent_binary() -> Path:
    """Locate the compiled ``kestrel-agent`` binary, preferring release over debug.

    Returns:
        Path to the compiled ``kestrel-agent`` executable.
    """
    for profile in ("release", "debug"):
        candidate = REPO_ROOT / "target" / profile / "kestrel-agent"
        if candidate.exists():
            return candidate
    pytest.skip("kestrel-agent binary not built")


class _ScriptedOpenAIServer:
    """Minimal local OpenAI-compatible HTTP server serving scripted model turns."""

    def __init__(self, responses: list[str]) -> None:
        """Initialize the scripted HTTP server with ordered assistant replies.

        Args:
            responses: Sequence of raw assistant content strings returned per POST.
        """
        self._responses = list(responses)
        self._lock = threading.Lock()
        self.received_messages: list[list[dict[str, str]]] = []
        self._server = self._build_server()
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def _build_server(self) -> ThreadingHTTPServer:
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                with outer._lock:
                    outer.received_messages.append(body.get("messages", []))
                    content = (
                        outer._responses.pop(0)
                        if outer._responses
                        else '{"final":"exhausted"}'
                    )
                payload = json.dumps(
                    {
                        "id": "chatcmpl-test",
                        "object": "chat.completion",
                        "created": 1,
                        "model": body.get("model", "mock"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": content},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 1,
                            "completion_tokens": 1,
                            "total_tokens": 2,
                        },
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        return ThreadingHTTPServer(("127.0.0.1", 0), _Handler)

    @property
    def base_url(self) -> str:
        """Return the base HTTP URL for this mock server."""
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> _ScriptedOpenAIServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


class _PythonFakeCheckpointModel:
    """Deterministic Python model implementing ``restore_checkpoint`` for resume tests."""

    def __init__(self, responses: list[str]) -> None:
        """Initialize the scripted Python checkpoint model.

        Args:
            responses: Ordered replies indexed by ``response_index``.
        """
        self.responses = list(responses)
        self.response_index = 0
        self.restored: harness.ModelCheckpoint | None = None

    def __call__(self, _messages: list[dict[str, str]]) -> str:
        reply = self.responses[self.response_index]
        self.response_index += 1
        return reply

    def restore_checkpoint(self, checkpoint: harness.ModelCheckpoint) -> None:
        """Restore model state from a validated checkpoint."""
        self.restored = checkpoint
        self.response_index = checkpoint.response_index


def _serialize_py_checkpoint(cp: harness.AgentCheckpoint) -> str:
    """Serialize a Python ``AgentCheckpoint`` to canonical JSON compatible with Rust.

    Args:
        cp: Validated Python checkpoint instance.

    Returns:
        JSON string representation matching the cross-language checkpoint schema.
    """
    return json.dumps(
        {
            "checkpoint_id": cp.checkpoint_id,
            "task": cp.task,
            "messages": [list(pair) for pair in cp.messages],
            "model": {
                "conversation_position": cp.model.conversation_position,
                "response_index": cp.model.response_index,
                "cached_token_ids": list(cp.model.cached_token_ids),
                "layer_offsets": list(cp.model.layer_offsets),
            },
        },
        ensure_ascii=False,
    )


def _deserialize_rust_checkpoint(raw: str) -> harness.AgentCheckpoint:
    """Parse a Rust-written checkpoint JSON string into Python ``AgentCheckpoint``.

    Args:
        raw: JSON text written by Rust ``kestrel-agent --checkpoint-out``.

    Returns:
        Validated Python ``AgentCheckpoint`` instance.
    """
    data = json.loads(raw)
    assert set(data.keys()) == {"checkpoint_id", "task", "messages", "model"}
    model_raw = data["model"]
    assert set(model_raw.keys()) == {
        "conversation_position",
        "response_index",
        "cached_token_ids",
        "layer_offsets",
    }
    model = harness.ModelCheckpoint(
        conversation_position=model_raw["conversation_position"],
        response_index=model_raw["response_index"],
        cached_token_ids=tuple(model_raw["cached_token_ids"]),
        layer_offsets=tuple(model_raw["layer_offsets"]),
    )
    cp = harness.AgentCheckpoint(
        checkpoint_id=data["checkpoint_id"],
        task=data["task"],
        messages=tuple((role, content) for role, content in data["messages"]),
        model=model,
    )
    cp.validate()
    return cp


def _run_rust_agent(
    agent_bin: Path,
    ws_dir: Path,
    server_url: str,
    extra_args: list[str],
    task: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Invoke the compiled ``kestrel-agent`` CLI against ``server_url``.

    Args:
        agent_bin: Path to ``kestrel-agent``.
        ws_dir: Workspace root directory.
        server_url: Mock OpenAI HTTP base URL.
        extra_args: Additional CLI flags.
        task: Optional positional task string (omitted when ``--resume`` is used).

    Returns:
        Completed subprocess result.
    """
    cmd = [
        str(agent_bin),
        "--root",
        str(ws_dir),
        "--server-url",
        server_url,
        "--model",
        "mock-model",
        "--yes",
        "--json",
        *extra_args,
    ]
    if task is not None:
        cmd.append(task)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=20)


def test_python_and_rust_bidirectional_receipt_and_checkpoint_roundtrip(tmp_path: Path):
    """Verify Python -> Rust and Rust -> Python receipt/checkpoint SHA-256 and resume parity."""
    agent_bin = _agent_binary()
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    (ws_dir / "note.txt").write_text("初始内容\n", encoding="utf-8")

    # 1. Python writes receipts (including UTF-8, nested arguments, error exit_state) & checkpoint.
    receipt_log = ws_dir / "receipts.jsonl"
    py_store = harness.ReceiptStore(receipt_log)
    py_r1 = harness.EffectReceipt(
        "call-1",
        "edit_file",
        {"path": "note.txt", "old": "初始", "new": "更新"},
        "ok",
        "edited note.txt",
        ("note.txt",),
    )
    py_r2 = harness.EffectReceipt(
        "call-2",
        "run_command",
        {"argv": ["/bin/sh", "-c", "echo 失败; exit 2"]},
        "error",
        "status: 2\noutput:\n失败\n",
        (),
    )
    py_store.put(py_r1)
    py_store.put(py_r2)

    py_messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "更新 note.txt 并创建结果文件"},
        {"role": "assistant", "content": '{"tool":"read_file","path":"note.txt"}'},
        {"role": "user", "content": "Tool result:\n初始内容\n"},
        {
            "role": "assistant",
            "content": '{"tool":"edit_file","path":"note.txt","old":"初始","new":"更新"}',
        },
        {"role": "user", "content": "Tool result:\nedited note.txt"},
        {
            "role": "assistant",
            "content": '{"tool":"run_command","argv":["/bin/sh","-c","echo 失败; exit 2"]}',
        },
        {"role": "user", "content": "Tool result:\nstatus: 2\noutput:\n失败\n"},
    ]
    py_cp = harness.create_checkpoint(
        "更新 note.txt 并创建结果文件",
        py_messages,
        harness.ModelCheckpoint(
            conversation_position=len(py_messages),
            response_index=3,
            cached_token_ids=(10, 20, 30),
            layer_offsets=(3, 3),
        ),
    )
    py_cp_path = tmp_path / "py_checkpoint.json"
    py_cp_path.write_text(_serialize_py_checkpoint(py_cp), encoding="utf-8")
    rust_cp_path = tmp_path / "rust_checkpoint.json"

    # 2. Rust resumes Python's checkpoint, reads Python's receipt log, appends call-3, writes Rust checkpoint.
    scripted_rust = [
        '{"tool":"write_file","path":"out.txt","content":"来自 Rust 的输出\\n"}',
        '{"final":"rust resumed and wrote out.txt"}',
    ]
    with _ScriptedOpenAIServer(scripted_rust) as server:
        proc = _run_rust_agent(
            agent_bin,
            ws_dir,
            server.base_url,
            [
                "--allow-writes",
                "--receipt-log",
                "receipts.jsonl",
                "--resume",
                str(py_cp_path),
                "--checkpoint-out",
                str(rust_cp_path),
            ],
        )
    assert proc.returncode == 0, proc.stderr
    rust_run = json.loads(proc.stdout)
    assert rust_run["completed"] is True
    assert rust_run["final_answer"] == "rust resumed and wrote out.txt"
    assert (ws_dir / "out.txt").read_text(encoding="utf-8") == "来自 Rust 的输出\n"

    # 3. Python strictly reopens the shared receipt log containing both Python and Rust receipts.
    reopened_py = harness.ReceiptStore(receipt_log)
    assert reopened_py.get("call-1") == py_r1
    assert reopened_py.get("call-2") == py_r2
    rust_r3 = reopened_py.get("call-3")
    assert rust_r3 is not None
    assert rust_r3.tool == "write_file"
    assert rust_r3.changed_artifacts == ("out.txt",)
    assert rust_r3.arguments == {"path": "out.txt", "content": "来自 Rust 的输出\n"}

    # 4. Python validates Rust's checkpoint SHA-256 and resumes it cleanly!
    rust_cp = _deserialize_rust_checkpoint(rust_cp_path.read_text(encoding="utf-8"))
    assert rust_cp.task == "更新 note.txt 并创建结果文件"
    assert len(rust_cp.messages) == len(py_messages) + 2

    py_ws = harness.Workspace(
        harness.ToolPolicy(ws_dir, allow_writes=True),
        lambda _action: True,
        reopened_py,
    )
    # Rust's snapshot_checkpoint sets response_index = result.events.len() (2).
    fake_model = _PythonFakeCheckpointModel(
        [
            "unused-0",
            "unused-1",
            '{"tool":"read_file","path":"out.txt"}',
            '{"final":"python resumed rust checkpoint"}',
        ]
    )
    py_resumed = harness.resume_agent(rust_cp, fake_model, py_ws)
    assert py_resumed.completed is True
    assert py_resumed.final == "python resumed rust checkpoint"
    assert py_resumed.events[0].result == "来自 Rust 的输出\n"


def test_truncated_tail_recovery_and_append_after_reopen_across_languages(tmp_path: Path):
    """Verify Rust cleanly truncates partial JSONL tails so Python can strictly reopen and append."""
    agent_bin = _agent_binary()
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    receipt_log = ws_dir / "receipts.jsonl"

    # Python writes call-1.
    py_r1 = harness.EffectReceipt(
        "call-1",
        "write_file",
        {"path": "a.txt", "content": "one\n"},
        "ok",
        "wrote a.txt",
        ("a.txt",),
    )
    harness.ReceiptStore(receipt_log).put(py_r1)

    # Simulate crash mid-write with partial UTF-8 bytes at EOF.
    with receipt_log.open("ab") as fh:
        fh.write(b'{"tool_call_id":"call-2","result":"\xe4\xb8')

    # Python strict store rejects the truncated file before Rust recovery.
    with pytest.raises(harness.AgentError, match="cannot load receipt log"):
        harness.ReceiptStore(receipt_log)

    # Rust opens with recovery, truncates partial tail on disk, and appends call-2.
    with _ScriptedOpenAIServer(
        [
            '{"tool":"write_file","path":"b.txt","content":"two\\n"}',
            '{"final":"recovered and appended"}',
        ]
    ) as server:
        proc = _run_rust_agent(
            agent_bin,
            ws_dir,
            server.base_url,
            ["--allow-writes", "--receipt-log", "receipts.jsonl"],
            task="write b.txt",
        )
    assert proc.returncode == 0, proc.stderr

    # Python strictly reopens and verifies both call-1 (Python) and call-2 (Rust).
    py_reopened = harness.ReceiptStore(receipt_log)
    assert py_reopened.get("call-1") == py_r1
    r2 = py_reopened.get("call-2")
    assert r2 is not None and r2.tool == "write_file" and r2.changed_artifacts == ("b.txt",)

    # Python appends call-3, then Rust reopens and finishes cleanly without error.
    py_r3 = harness.EffectReceipt(
        "call-3",
        "write_file",
        {"path": "c.txt", "content": "three\n"},
        "ok",
        "wrote c.txt",
        ("c.txt",),
    )
    py_reopened.put(py_r3)

    with _ScriptedOpenAIServer(['{"final":"all three verified"}']) as server:
        proc2 = _run_rust_agent(
            agent_bin,
            ws_dir,
            server.base_url,
            ["--allow-writes", "--receipt-log", "receipts.jsonl"],
            task="verify log",
        )
    assert proc2.returncode == 0, proc2.stderr
    assert len(receipt_log.read_text(encoding="utf-8").splitlines()) == 3


def test_corrupted_complete_receipts_and_checkpoints_are_rejected_by_rust(tmp_path: Path):
    """Verify Rust rejects tampered, malformed, and unknown-field records rather than ignoring them."""
    agent_bin = _agent_binary()
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    receipt_log = ws_dir / "receipts.jsonl"

    r1 = harness.EffectReceipt(
        "call-1", "write_file", {"path": "a.txt", "content": "x\n"}, "ok", "wrote a.txt", ("a.txt",)
    )
    r2 = harness.EffectReceipt(
        "call-2", "write_file", {"path": "b.txt", "content": "y\n"}, "ok", "wrote b.txt", ("b.txt",)
    )
    valid_1 = json.dumps(r1.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    r2_dict = r2.to_dict()

    tampered_dict = dict(r2_dict, result="tampered")
    tampered_line = json.dumps(tampered_dict, sort_keys=True, separators=(",", ":"))
    unknown_dict = dict(r2_dict, unknown_field="bad")
    unknown_line = json.dumps(unknown_dict, sort_keys=True, separators=(",", ":"))

    corrupt_receipt_cases = [
        ("tampered_with_nl", f"{valid_1}\n{tampered_line}\n"),
        ("tampered_no_nl", f"{valid_1}\n{tampered_line}"),
        ("unknown_field_with_nl", f"{valid_1}\n{unknown_line}\n"),
        ("unknown_field_no_nl", f"{valid_1}\n{unknown_line}"),
        ("malformed_complete_line", f"{valid_1}\n{{not valid json}}\n"),
    ]

    with _ScriptedOpenAIServer(['{"final":"should never run"}'] * 20) as server:
        for case_name, content in corrupt_receipt_cases:
            receipt_log.write_text(content, encoding="utf-8")
            proc = _run_rust_agent(
                agent_bin,
                ws_dir,
                server.base_url,
                ["--receipt-log", "receipts.jsonl"],
                task="inspect",
            )
            assert proc.returncode != 0, f"Rust must reject corrupt receipt case `{case_name}`"
            # File must remain untouched when rejected.
            assert receipt_log.read_text(encoding="utf-8") == content

        # Now test corrupted / unknown-field checkpoints on `--resume`.
        valid_cp = harness.create_checkpoint(
            "inspect",
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "inspect"}],
            harness.ModelCheckpoint(2, 0, (), (0,)),
        )
        valid_cp_obj = json.loads(_serialize_py_checkpoint(valid_cp))

        bad_cp_cases = [
            ("unknown_top_field", json.dumps({**valid_cp_obj, "extra": 1})),
            (
                "unknown_model_field",
                json.dumps({**valid_cp_obj, "model": {**valid_cp_obj["model"], "extra": True}}),
            ),
            ("tampered_task", json.dumps({**valid_cp_obj, "task": "evil"})),
            ("bad_digest", json.dumps({**valid_cp_obj, "checkpoint_id": "0" * 64})),
            ("malformed_json", "{broken"),
        ]
        cp_path = tmp_path / "bad_cp.json"
        for case_name, raw_cp in bad_cp_cases:
            cp_path.write_text(raw_cp, encoding="utf-8")
            proc = _run_rust_agent(
                agent_bin,
                ws_dir,
                server.base_url,
                ["--resume", str(cp_path)],
            )
            assert proc.returncode != 0, f"Rust must reject corrupt checkpoint case `{case_name}`"


def test_cross_language_crash_recovery_deduplicates_side_effects_on_resume(tmp_path: Path):
    """Verify Rust resuming a Python checkpoint skips already-receipted side effects after crash."""
    agent_bin = _agent_binary()
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    (ws_dir / "app.txt").write_text("v1\n", encoding="utf-8")
    receipt_log = ws_dir / "receipts.jsonl"

    marker_cmd = ("/bin/sh", "-c", "echo tick >> counter.log && echo ok")
    py_store = harness.ReceiptStore(receipt_log)
    py_ws = harness.Workspace(
        harness.ToolPolicy(ws_dir, allow_writes=True, allowed_commands=(marker_cmd,)),
        lambda _action: True,
        py_store,
    )

    # 1. Python executes read_file -> edit_file (call-1), saves checkpoint, then executes
    # run_command (call-2) before crashing with a truncated tail.
    assert py_ws.execute(harness.ToolAction("read_file", {"path": "app.txt"})) == "v1\n"
    assert (
        py_ws.execute(
            harness.ToolAction(
                "edit_file", {"path": "app.txt", "old": "v1", "new": "v2"}
            )
        )
        == "edited app.txt"
    )

    py_messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "update app and tick once"},
        {"role": "assistant", "content": '{"tool":"read_file","path":"app.txt"}'},
        {"role": "user", "content": "Tool result:\nv1\n"},
        {
            "role": "assistant",
            "content": '{"tool":"edit_file","path":"app.txt","old":"v1","new":"v2"}',
        },
        {"role": "user", "content": "Tool result:\nedited app.txt"},
    ]
    py_cp = harness.create_checkpoint(
        "update app and tick once",
        py_messages,
        harness.ModelCheckpoint(len(py_messages), 2, (), (0,)),
    )
    py_cp_path = tmp_path / "pre_crash_cp.json"
    py_cp_path.write_text(_serialize_py_checkpoint(py_cp), encoding="utf-8")

    # Side-effecting command executes and writes receipt call-2 before crash.
    cmd_res = py_ws.execute(
        harness.ToolAction("run_command", {"argv": list(marker_cmd)})
    )
    assert cmd_res == "status: 0\noutput:\nok\n"
    assert (ws_dir / "counter.log").read_text(encoding="utf-8").splitlines() == ["tick"]

    # Append partial crash line after call-2.
    with receipt_log.open("a", encoding="utf-8") as fh:
        fh.write('{"tool_call_id":"call-3","tool":"write_')

    # 2. Rust resumes from Python's pre-crash checkpoint; model replays run_command then finishes.
    replay_cmd_json = json.dumps({"tool": "run_command", "argv": list(marker_cmd)})
    with _ScriptedOpenAIServer(
        [replay_cmd_json, '{"final":"recovered without duplicate tick"}']
    ) as server:
        proc = _run_rust_agent(
            agent_bin,
            ws_dir,
            server.base_url,
            [
                "--allow-writes",
                "--allow-command",
                '/bin/sh -c "echo tick >> counter.log && echo ok"',
                "--receipt-log",
                "receipts.jsonl",
                "--resume",
                str(py_cp_path),
            ],
        )

    assert proc.returncode == 0, proc.stderr
    run_out = json.loads(proc.stdout)
    assert run_out["completed"] is True
    assert run_out["final_answer"] == "recovered without duplicate tick"
    assert run_out["events"][0]["result"] == "status: 0\noutput:\nok\n"

    # Side effect must have executed ONLY ONCE across the crash + cross-language resume!
    assert (ws_dir / "counter.log").read_text(encoding="utf-8").splitlines() == ["tick"]

    # Python strictly reopens the recovered log with exact 2 verified receipts.
    reopened = harness.ReceiptStore(receipt_log)
    assert reopened.get("call-1") is not None
    assert reopened.get("call-2") is not None
    assert reopened.get("call-3") is None


class _SteeringDispatchOpenAIServer:
    """OpenAI-compatible HTTP server routing scripted replies by branch steering key."""

    def __init__(self, scripts_by_marker: dict[str, list[str]]) -> None:
        """Initialize scripted reply queues keyed by a steering marker substring.

        Args:
            scripts_by_marker: Mapping from steering marker to ordered assistant replies.
        """
        self._scripts = {k: list(v) for k, v in scripts_by_marker.items()}
        self._lock = threading.Lock()
        self._server = self._build_server()
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def _build_server(self) -> ThreadingHTTPServer:
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                msgs = body.get("messages", [])
                joined = "\n".join(m.get("content", "") for m in msgs)
                with outer._lock:
                    content = '{"final":"unmatched"}'
                    for marker, queue in outer._scripts.items():
                        if marker in joined and queue:
                            content = queue.pop(0)
                            break
                payload = json.dumps(
                    {
                        "id": "chatcmpl-branch",
                        "object": "chat.completion",
                        "created": 1,
                        "model": body.get("model", "mock"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": content},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 16,
                            "completion_tokens": 4,
                            "total_tokens": 20,
                        },
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        return ThreadingHTTPServer(("127.0.0.1", 0), _Handler)

    @property
    def base_url(self) -> str:
        """Return the base HTTP URL for this steering-aware mock server."""
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> _SteeringDispatchOpenAIServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


def test_rust_agent_eval_case_matches_python_report_format(tmp_path: Path):
    """Verify ``kestrel-agent --eval-case`` matches Python EvaluationReport rendering."""
    agent_bin = _agent_binary()
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    (ws_dir / "app.txt").write_text("v1\n", encoding="utf-8")
    case_path = tmp_path / "case.json"
    case_path.write_text(
        json.dumps(
            {
                "final_contains": "updated",
                "files": [{"path": "app.txt", "content": "v2\n"}],
                "results": [{"tool": "edit_file", "contains": "edited app.txt"}],
                "receipts": [
                    {
                        "tool_call_id": "call-1",
                        "tool": "edit_file",
                        "exit_state": "ok",
                        "result_contains": "edited app.txt",
                        "changed_artifacts": ["app.txt"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with _ScriptedOpenAIServer(
        [
            '{"tool":"read_file","path":"app.txt"}',
            '{"tool":"edit_file","path":"app.txt","old":"v1","new":"v2"}',
            '{"final":"updated app.txt"}',
        ]
    ) as server:
        proc = _run_rust_agent(
            agent_bin,
            ws_dir,
            server.base_url,
            [
                "--allow-writes",
                "--receipt-log",
                "receipts.jsonl",
                "--eval-case",
                str(case_path),
                "Update app.txt to v2",
            ],
        )

    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["evaluation"]["passed"] is True

    expected_report = harness.EvaluationReport(
        (
            harness.EvaluationCheck("final", True, "required final observed"),
            harness.EvaluationCheck("file:app.txt", True, "content matches"),
            harness.EvaluationCheck(
                "result:edit_file", True, "required result observed"
            ),
            harness.EvaluationCheck("receipt:call-1", True, "receipt facts match"),
        )
    )
    assert payload["evaluation"]["rendered"] == expected_report.render()


def test_rust_agent_branch_fork_steer_select_from_python_checkpoint(tmp_path: Path):
    """Verify Rust ``--branch`` forks a Python checkpoint into isolated passing/failing branches."""
    agent_bin = _agent_binary()
    base_ws = tmp_path / "base_ws"
    base_ws.mkdir()
    (base_ws / "note.txt").write_text("v0\n", encoding="utf-8")
    receipt_log = base_ws / "receipts.jsonl"

    py_store = harness.ReceiptStore(receipt_log)
    py_ws = harness.Workspace(
        harness.ToolPolicy(base_ws, allow_writes=True),
        lambda _action: True,
        py_store,
    )
    assert py_ws.execute(harness.ToolAction("read_file", {"path": "note.txt"})) == "v0\n"
    assert (
        py_ws.execute(
            harness.ToolAction(
                "edit_file", {"path": "note.txt", "old": "v0", "new": "v1"}
            )
        )
        == "edited note.txt"
    )

    py_messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Task: upgrade note to v2"},
        {"role": "assistant", "content": '{"tool":"read_file","path":"note.txt"}'},
        {"role": "user", "content": "Tool result:\nv0\n"},
        {
            "role": "assistant",
            "content": '{"tool":"edit_file","path":"note.txt","old":"v0","new":"v1"}',
        },
        {"role": "user", "content": "Tool result:\nedited note.txt"},
    ]
    py_cp = harness.create_checkpoint(
        "upgrade note to v2",
        py_messages,
        harness.ModelCheckpoint(len(py_messages), 2, (), (0,)),
    )
    cp_path = tmp_path / "cp.json"
    cp_path.write_text(_serialize_py_checkpoint(py_cp), encoding="utf-8")

    case_path = tmp_path / "eval_case.json"
    case_path.write_text(
        json.dumps(
            {
                "final_contains": "v2-done",
                "files": [{"path": "note.txt", "content": "v2\n"}],
                "receipts": [
                    {
                        "tool_call_id": "call-1",
                        "tool": "edit_file",
                        "exit_state": "ok",
                        "result_contains": "edited note.txt",
                        "changed_artifacts": ["note.txt"],
                    },
                    {
                        "tool_call_id": "call-2",
                        "tool": "edit_file",
                        "exit_state": "ok",
                        "result_contains": "edited note.txt",
                        "changed_artifacts": ["note.txt"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    branch_dir = tmp_path / "branches"
    scripts = {
        "MARKER_BAD": [
            '{"tool":"read_file","path":"note.txt"}',
            '{"tool":"edit_file","path":"note.txt","old":"v1","new":"wrong"}',
            '{"final":"v2-done"}',
        ],
        "MARKER_GOOD": [
            '{"tool":"read_file","path":"note.txt"}',
            '{"tool":"edit_file","path":"note.txt","old":"v1","new":"v2"}',
            '{"final":"v2-done"}',
        ],
    }

    with _SteeringDispatchOpenAIServer(scripts) as server:
        proc = _run_rust_agent(
            agent_bin,
            base_ws,
            server.base_url,
            [
                "--allow-writes",
                "--receipt-log",
                "receipts.jsonl",
                "--resume",
                str(cp_path),
                "--eval-case",
                str(case_path),
                "--branch",
                "bad=Use MARKER_BAD strategy",
                "--branch",
                "good=Use MARKER_GOOD strategy",
                "--select-branch",
                "good",
                "--branch-work-dir",
                str(branch_dir),
            ],
        )

    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["passed"] is True
    assert out["selected_branch"] == "good"
    by_name = {b["name"]: b for b in out["branches"]}
    assert by_name["bad"]["evaluation"]["passed"] is False
    assert by_name["good"]["evaluation"]["passed"] is True

    # Base workspace remained untouched and forked workspaces are mutually isolated.
    assert (base_ws / "note.txt").read_text(encoding="utf-8") == "v1\n"
    assert (branch_dir / "branch-0-bad" / "note.txt").read_text(encoding="utf-8") == "wrong\n"
    assert (branch_dir / "branch-1-good" / "note.txt").read_text(encoding="utf-8") == "v2\n"

    # Selecting the failing branch must fail closed with non-zero exit status.
    branch_dir_fail = tmp_path / "branches_fail"
    with _SteeringDispatchOpenAIServer(scripts) as server:
        proc_fail = _run_rust_agent(
            agent_bin,
            base_ws,
            server.base_url,
            [
                "--allow-writes",
                "--receipt-log",
                "receipts.jsonl",
                "--resume",
                str(cp_path),
                "--eval-case",
                str(case_path),
                "--branch",
                "bad=Use MARKER_BAD strategy",
                "--branch",
                "good=Use MARKER_GOOD strategy",
                "--select-branch",
                "bad",
                "--branch-work-dir",
                str(branch_dir_fail),
            ],
        )
    assert proc_fail.returncode != 0
    assert "must pass its evaluation report" in proc_fail.stderr
