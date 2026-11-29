"""Day 3 Task 7: cross-check file bytes, events, and persisted receipts."""

import json
import sys

import pytest

from tiny_llm.harness import ReceiptStore, ToolPolicy, Workspace, run_agent


@pytest.mark.parametrize("exit_status", [0, 3])
def test_scripted_cycle_preserves_validation_evidence(tmp_path, exit_status):
    source = tmp_path / "app.py"
    source.write_text("answer = 1\n")
    validation = (
        sys.executable, "-c",
        "from pathlib import Path; import sys; "
        "assert Path('app.py').read_text() == 'answer = 2\\n'; "
        f"print('checked bytes'); sys.exit({exit_status})",
    )
    approvals = []
    log = tmp_path / "receipts.jsonl"
    workspace = Workspace(
        ToolPolicy(tmp_path, allow_writes=True, allowed_commands=(validation,)),
        lambda action: approvals.append(action.tool) or True,
        ReceiptStore(log),
    )
    responses = iter([
        '{"tool":"read_file","path":"app.py"}',
        '{"tool":"edit_file","path":"app.py","old":"1","new":"2"}',
        json.dumps({"tool": "run_command", "argv": list(validation)}),
        '{"final":"finished"}',
    ])
    result = run_agent("change and check app.py", lambda _: next(responses), workspace)
    assert result.completed and result.final == "finished"
    assert len(result.events) == 4
    assert result.events[0].result == "answer = 1\n"
    assert result.events[1].result == "edited app.py"
    assert result.events[2].result == f"status: {exit_status}\noutput:\nchecked bytes\n"
    assert approvals == ["edit_file", "run_command"]
    assert source.read_text() == "answer = 2\n"
    assert workspace.modified_files == ("app.py",)
    assert len(log.read_text().splitlines()) == 2
    reopened = ReceiptStore(log)
    edit = reopened.get("call-1")
    validation_receipt = reopened.get("call-2")
    assert edit.result == result.events[1].result
    assert edit.changed_artifacts == ("app.py",)
    assert validation_receipt.result == result.events[2].result
    assert validation_receipt.arguments == {"argv": list(validation)}
    assert validation_receipt.changed_artifacts == ()
    assert validation_receipt.exit_state == ("ok" if exit_status == 0 else "error")
