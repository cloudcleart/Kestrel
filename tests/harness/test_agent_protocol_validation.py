from types import SimpleNamespace

import pytest

from tiny_llm.harness import AgentError, FinalAction, parse_action, run_agent


@pytest.mark.parametrize(
    "response",
    [
        "not json",
        "[]",
        '{"final":"   "}',
        '{"final":42}',
        '{"final":"done","extra":true}',
        '{"final":"done"} trailing',
        '{"final":"done"} {"final":"again"}',
        '{"tool":"unknown"}',
        '{"tool":"write_file","path":"x","content":"y"}',
        '{"tool":"read_file"}',
        '{"tool":"read_file","path":"x","extra":true}',
        '{"tool":"read_file","path":42}',
    ],
)
def test_invalid_action_is_observed_without_dispatch(response):
    tools = frozenset({"read_file"})
    with pytest.raises(AgentError) as caught:
        parse_action(response, tools)
    error_result = f"error: {caught.value}"
    executed = []
    workspace = SimpleNamespace(available_tools=tools, execute=executed.append)
    seen = []
    callbacks = []

    def generate(messages):
        seen.append(messages)
        return response if len(seen) == 1 else '{"final":"recovered"}'

    result = run_agent("inspect", generate, workspace, on_event=callbacks.append)

    assert result.completed
    assert result.final == "recovered"
    assert executed == []
    assert seen[1][-2:] == [
        {"role": "assistant", "content": response},
        {"role": "user", "content": f"Tool result:\n{error_result}"},
    ]
    assert result.events[0].response == response
    assert result.events[0].action is None
    assert result.events[0].result == error_result
    assert result.events[1].action == FinalAction("recovered")
    assert tuple(callbacks) == result.events


@pytest.mark.parametrize("argv", ["[]", '"python"', "[1]", '[""]'])
def test_command_arguments_must_be_a_nonempty_string_array(argv):
    with pytest.raises(AgentError, match="argv"):
        parse_action(
            '{"tool":"run_command","argv":' + argv + "}",
            frozenset({"run_command"}),
        )
