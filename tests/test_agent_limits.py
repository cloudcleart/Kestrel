from types import SimpleNamespace

import pytest

from tiny_llm.harness import AgentLimits, build_system_prompt, initial_messages, run_agent


@pytest.mark.parametrize(
    "field",
    ["max_steps", "max_context_chars", "max_invalid_actions", "max_identical_actions"],
)
@pytest.mark.parametrize("value", [0, -1])
def test_nonpositive_budget_is_rejected(field, value):
    with pytest.raises(ValueError, match="positive"):
        AgentLimits(**{field: value})


@pytest.mark.parametrize("offset", [-1, 0])
def test_context_boundary_is_checked_before_each_model_call(offset):
    calls = []
    executed = []

    def execute(action):
        executed.append(action)
        return "工具结果\n" * 20

    workspace = SimpleNamespace(
        available_tools=frozenset({"read_file"}), execute=execute
    )
    task = "读取文件"
    initial = initial_messages(task, build_system_prompt(workspace))
    initial_size = sum(len(message["content"]) for message in initial)

    def generate(messages):
        calls.append(messages)
        return '{"tool":"read_file","path":"README.md"}'

    result = run_agent(
        task,
        generate,
        workspace,
        AgentLimits(max_steps=3, max_context_chars=initial_size + offset),
    )

    assert result.reason == "context_limit"
    assert not result.completed
    assert result.final is None
    expected_calls = 0 if offset == -1 else 1
    assert len(calls) == len(executed) == len(result.events) == expected_calls
    if expected_calls:
        assert result.events[0].result == "工具结果\n" * 20
