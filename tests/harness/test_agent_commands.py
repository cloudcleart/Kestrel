"""Focused Day 3 command execution checks, independent of receipts."""

import sys

import pytest

from tiny_llm.harness import ToolAction, ToolPolicy, Workspace


def workspace_for(tmp_path, code, confirm=lambda _: True, **limits):
    argv = [sys.executable, "-c", code]
    workspace = Workspace(ToolPolicy(tmp_path, allowed_commands=(tuple(argv),), **limits), confirm)
    return workspace, argv


@pytest.mark.parametrize("status", [0, 3])
def test_real_command_status_output_and_cwd(tmp_path, status):
    (tmp_path / "marker").write_text("workspace")
    workspace, argv = workspace_for(tmp_path, f"from pathlib import Path; import sys; print(Path('marker').read_text()); print('stderr', file=sys.stderr); sys.exit({status})")
    assert workspace.execute(ToolAction("run_command", {"argv": argv})) == f"status: {status}\noutput:\nworkspace\nstderr\n"


@pytest.mark.parametrize("argv", [[], "python", [1], [""], ["bad\0arg"], ["echo", "no"]])
def test_invalid_commands_do_not_request_approval(tmp_path, argv):
    approvals = []
    workspace, _ = workspace_for(tmp_path, "pass", lambda action: approvals.append(action) or True)
    assert workspace.execute(ToolAction("run_command", {"argv": argv})).startswith("error:")
    assert approvals == []


def test_denied_command_does_not_run(tmp_path):
    workspace, argv = workspace_for(tmp_path, "from pathlib import Path; Path('marker').touch()", lambda _: False)
    assert workspace.execute(ToolAction("run_command", {"argv": argv})) == "error: operator denied the tool action"
    assert not (tmp_path / "marker").exists()


def test_timeout_preserves_partial_output(tmp_path):
    workspace, argv = workspace_for(tmp_path, "import time; print('started', flush=True); time.sleep(10)", command_timeout_seconds=0.5)
    assert workspace.execute(ToolAction("run_command", {"argv": argv})) == "status: timeout\noutput:\nstarted\n"


def test_combined_output_byte_limit(tmp_path):
    workspace, argv = workspace_for(tmp_path, "import sys; sys.stdout.write('你好'); sys.stderr.write('abc')", max_file_bytes=7)
    result = workspace.execute(ToolAction("run_command", {"argv": argv}))
    assert result == "status: 0\noutput:\n你好a"


def test_callback_cannot_change_command(tmp_path):
    approvals = []
    def confirm(action):
        approvals.append(action)
        action.arguments["argv"].append("unexpected")
        return True
    workspace, argv = workspace_for(tmp_path, "import sys; print(len(sys.argv))", confirm)
    assert workspace.execute(ToolAction("run_command", {"argv": argv})) == "status: 0\noutput:\n1\n"
    assert len(approvals) == 1
