"""Regression checks for Day 3 read-before-write preflight."""

import hashlib

import pytest

from tiny_llm.harness import ToolAction, ToolPolicy, Workspace


def test_read_digest_preserves_original_bytes(tmp_path):
    data = b"answer = 1\r\n"
    (tmp_path / "app.py").write_bytes(data)
    workspace = Workspace(ToolPolicy(tmp_path))
    assert workspace.read_file("./app.py") == data.decode()
    assert workspace._observed == {"app.py": hashlib.sha256(data).hexdigest()}


@pytest.mark.parametrize(
    "tool, arguments, message",
    [
        ("edit_file", {"old": "", "new": "x"}, "non-empty"),
        ("edit_file", {"old": "missing", "new": "x"}, "exactly once"),
        ("edit_file", {"old": "a", "new": "x"}, "exactly once"),
        ("edit_file", {"old": "aa", "new": "你好"}, "exceeds"),
        ("write_file", {"content": "你好"}, "exceeds"),
    ],
)
def test_invalid_proposals_never_ask_approval(tmp_path, tool, arguments, message):
    path = tmp_path / "app.py"
    path.write_text("aa")
    approvals = []
    workspace = Workspace(
        ToolPolicy(tmp_path, allow_writes=True, max_write_bytes=4),
        lambda action: approvals.append(action) or True,
    )
    workspace.read_file("app.py")
    observed = workspace._observed.copy()
    result = workspace.execute(ToolAction(tool, {"path": "app.py", **arguments}))
    assert message in result
    assert approvals == []
    assert path.read_text() == "aa"
    assert workspace._observed == observed


def test_new_file_requires_existing_parent(tmp_path):
    approvals = []
    workspace = Workspace(
        ToolPolicy(tmp_path, allow_writes=True),
        lambda action: approvals.append(action) or False,
    )
    result = workspace.execute(
        ToolAction("write_file", {"path": "missing/new.txt", "content": "new"})
    )
    assert "parent directory" in result
    assert approvals == []
    result = workspace.execute(
        ToolAction("write_file", {"path": "new.txt", "content": "new"})
    )
    assert "operator denied" in result
    assert len(approvals) == 1
    assert not (tmp_path / "new.txt").exists()


@pytest.mark.parametrize("tool", ["write_file", "edit_file"])
@pytest.mark.parametrize("decision", [None, False, 1, "yes"])
def test_approval_requires_literal_true(tmp_path, tool, decision):
    path = tmp_path / "app.py"
    path.write_text("answer = 1")
    calls = []
    workspace = Workspace(
        ToolPolicy(tmp_path, allow_writes=True),
        lambda action: calls.append(action) or decision,
    )
    workspace.read_file("app.py")
    arguments = {"content": "answer = 2"} if tool == "write_file" else {"old": "1", "new": "2"}
    assert workspace.execute(ToolAction(tool, {"path": "app.py", **arguments})) == "error: operator denied the tool action"
    assert len(calls) == 1
    assert path.read_text() == "answer = 1"


@pytest.mark.parametrize("tool", ["write_file", "edit_file"])
@pytest.mark.parametrize("delete", [False, True])
def test_approval_rechecks_without_refreshing_observation(tmp_path, tool, delete):
    path = tmp_path / "app.py"
    path.write_text("answer = 1")
    calls = []

    def confirm(action):
        calls.append(action)
        if delete:
            path.unlink()
        else:
            path.write_text("answer = 9")
        return True

    workspace = Workspace(ToolPolicy(tmp_path, allow_writes=True), confirm)
    workspace.read_file("app.py")
    observed = workspace._observed.copy()
    arguments = {"content": "answer = 2"} if tool == "write_file" else {"old": "1", "new": "2"}
    result = workspace.execute(ToolAction(tool, {"path": "app.py", **arguments}))
    assert result == "error: file changed since it was read"
    assert len(calls) == 1
    assert workspace._observed == observed
    assert workspace.modified_files == ()
    if delete:
        assert not path.exists()
    else:
        assert path.read_text() == "answer = 9"


def test_new_destination_appearing_during_approval_is_preserved(tmp_path):
    path = tmp_path / "new.txt"

    def confirm(_action):
        path.write_text("external")
        return True

    workspace = Workspace(ToolPolicy(tmp_path, allow_writes=True), confirm)
    result = workspace.execute(ToolAction("write_file", {"path": "new.txt", "content": "agent"}))
    assert result == "error: file changed since it was read"
    assert path.read_text() == "external"


@pytest.mark.parametrize("tool", ["write_file", "edit_file"])
@pytest.mark.parametrize("fail", [False, True])
def test_atomic_replacement_and_cleanup(tmp_path, monkeypatch, tool, fail):
    import os
    import sys

    path = tmp_path / "app.py"
    path.write_bytes(b"answer = 1\r\n")
    workspace = Workspace(ToolPolicy(tmp_path, allow_writes=True), lambda _: True)
    workspace.read_file("app.py")
    original_observation = workspace._observed.copy()
    real_replace = os.replace
    replacements = []

    def replace(source, destination):
        assert source.parent == destination.parent == tmp_path
        assert path.read_bytes() == b"answer = 1\r\n"
        assert source.read_bytes() == b"answer = 2\r\n"
        replacements.append(source)
        if fail:
            raise OSError("replacement failed")
        real_replace(source, destination)

    monkeypatch.setattr(sys.modules[Workspace.__module__].os, "replace", replace)
    arguments = {"content": "answer = 2\r\n"} if tool == "write_file" else {"old": "1", "new": "2"}
    result = workspace.execute(ToolAction(tool, {"path": "./app.py", **arguments}))
    assert len(replacements) == 1
    assert not replacements[0].exists()
    if fail:
        assert "replacement failed" in result
        assert path.read_bytes() == b"answer = 1\r\n"
        assert workspace.modified_files == ()
        assert workspace._observed == original_observation
    else:
        assert result == ("wrote app.py" if tool == "write_file" else "edited app.py")
        assert path.read_bytes() == b"answer = 2\r\n"
        assert workspace.modified_files == ("app.py",)
