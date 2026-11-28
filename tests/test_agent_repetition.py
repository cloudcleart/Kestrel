from types import SimpleNamespace

import pytest

from tiny_llm.harness import AgentLimits, run_agent


READ_A = '{"tool":"read_file","path":"a"}'
READ_A_REORDERED = '{ "path": "a", "tool": "read_file" }'
READ_B = '{"tool":"read_file","path":"b"}'
FINAL = '{"final":"done"}'


@pytest.mark.parametrize(
    "responses,budget,reason,executions",
    [
        ([READ_A, READ_A_REORDERED, READ_A, FINAL], 2, "repeated_action_limit", 2),
        ([READ_A, READ_A, FINAL], 2, "completed", 2),
        ([READ_A, READ_A, FINAL], 1, "repeated_action_limit", 1),
        ([READ_A, READ_B, READ_A, FINAL], 1, "completed", 3),
        ([READ_A, "not json", READ_A, FINAL], 1, "completed", 2),
    ],
)
def test_consecutive_action_budget(responses, budget, reason, executions):
    queued = iter(responses)
    calls = []
    executed = []
    callbacks = []

    def generate(messages):
        calls.append(messages)
        return next(queued)

    def execute(action):
        executed.append(action)
        return "file contents"

    workspace = SimpleNamespace(
        available_tools=frozenset({"read_file"}), execute=execute
    )
    run = run_agent(
        "inspect",
        generate,
        workspace,
        AgentLimits(max_steps=8, max_identical_actions=budget),
        callbacks.append,
    )

    assert run.reason == reason
    assert run.completed == (reason == "completed")
    assert len(executed) == executions
    assert tuple(callbacks) == run.events
    assert len(calls) == len(run.events)
    assert [event.step for event in run.events] == list(range(1, len(calls) + 1))
    if reason == "repeated_action_limit":
        assert len(calls) == executions + 1
        assert run.final is None
        assert run.events[-1].action == executed[-1]
        assert run.events[-1].result == "error: identical action loop detected"
    else:
        assert run.final == "done"
