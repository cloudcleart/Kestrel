"""Action protocol: schema definitions, strict JSON parsing, and prompt rendering."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol


class AgentError(ValueError):
    """A recoverable error that can be returned to the model."""


@dataclass(frozen=True)
class FinalAction:
    """A model response that finishes the task."""

    final: str


@dataclass(frozen=True)
class ToolAction:
    """One validated tool request from the model."""

    tool: str
    arguments: dict[str, Any]


AgentAction = FinalAction | ToolAction


class ToolPolicyView(Protocol):
    """Read-only policy attributes consumed when rendering the system prompt."""

    @property
    def allowed_commands(self) -> tuple[tuple[str, ...], ...]:
        """Exact command argument vectors permitted for ``run_command``."""
        ...


class ToolHost(Protocol):
    """Structural contract required from a workspace when building the prompt."""

    @property
    def available_tools(self) -> frozenset[str]:
        """Set of tool names enabled for the current agent run."""
        ...

    @property
    def policy(self) -> ToolPolicyView:
        """Read-only policy describing command allowlists and limits."""
        ...


@dataclass(frozen=True)
class ToolSpec:
    """Schema and system-prompt example for one registered harness tool."""

    name: str
    required_fields: frozenset[str]
    optional_fields: frozenset[str]
    prompt_example: str


# Single source of truth for tool schema validation and prompt rendering order.
TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="list_files",
        required_fields=frozenset(),
        optional_fields=frozenset({"path"}),
        prompt_example='{"tool":"list_files","path":"."}',
    ),
    ToolSpec(
        name="read_file",
        required_fields=frozenset({"path"}),
        optional_fields=frozenset(),
        prompt_example='{"tool":"read_file","path":"README.md"}',
    ),
    ToolSpec(
        name="write_file",
        required_fields=frozenset({"path", "content"}),
        optional_fields=frozenset(),
        prompt_example='{"tool":"write_file","path":"hello.py","content":"..."}',
    ),
    ToolSpec(
        name="edit_file",
        required_fields=frozenset({"path", "old", "new"}),
        optional_fields=frozenset(),
        prompt_example='{"tool":"edit_file","path":"hello.py","old":"...","new":"..."}',
    ),
    ToolSpec(
        name="run_command",
        required_fields=frozenset({"argv"}),
        optional_fields=frozenset(),
        prompt_example='{"tool":"run_command","argv":["exact","arguments"]}',
    ),
)

# Maps each supported tool name to (required_fields, optional_fields).
TOOL_FIELDS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    spec.name: (spec.required_fields, spec.optional_fields) for spec in TOOL_SPECS
}


def parse_action(
    response: str,
    available_tools: frozenset[str] | None = None,
) -> AgentAction:
    """
    Strictly parses and validates exactly one JSON action from model output.

    Args:
        response: Raw JSON string returned by the model.
        available_tools: Optional set of enabled tool names; when supplied,
            disabled tools raise ``AgentError``.

    Returns:
        A validated ``FinalAction`` or ``ToolAction``.

    Raises:
        AgentError: If the payload is not valid JSON, is not a single object,
            names an unknown/disabled tool, or fails field/type validation.
    """
    try:
        raw = json.loads(response)
    except json.JSONDecodeError as error:
        raise AgentError(f"response is not valid JSON: {error.msg}") from error
    if not isinstance(raw, dict):
        raise AgentError("action must be a JSON object")

    # Terminal response: must contain only a non-empty "final" summary.
    if "final" in raw:
        if set(raw) != {"final"}:
            raise AgentError("final action must contain only final")
        if not isinstance(raw["final"], str) or not raw["final"].strip():
            raise AgentError("final must be a non-empty string")
        return FinalAction(raw["final"])

    # Tool invocation: verify tool identity, policy authorization, and field schema.
    tool = raw.get("tool")
    if not isinstance(tool, str) or tool not in TOOL_FIELDS:
        raise AgentError(f"unknown tool: {tool}")
    if available_tools is not None and tool not in available_tools:
        raise AgentError(f"tool not enabled: {tool}")
    required, optional = TOOL_FIELDS[tool]
    supplied = set(raw) - {"tool"}
    missing = required - supplied
    extra = supplied - required - optional
    if missing:
        raise AgentError(f"missing fields for {tool}: {', '.join(sorted(missing))}")
    if extra:
        raise AgentError(f"unexpected fields for {tool}: {', '.join(sorted(extra))}")

    # Validate argument types: argv requires a non-empty list of strings; all others are strings.
    arguments = {name: value for name, value in raw.items() if name != "tool"}
    for name, value in arguments.items():
        if name == "argv":
            if (
                not isinstance(value, list)
                or not value
                or any(not isinstance(part, str) or not part for part in value)
            ):
                raise AgentError("argv must be a non-empty array of non-empty strings")
        elif not isinstance(value, str):
            raise AgentError(f"{name} must be a string")
    return ToolAction(tool, arguments)


def build_system_prompt(workspace: ToolHost) -> str:
    """
    Renders the system prompt advertising only the tools authorized for this run.

    Args:
        workspace: Any object satisfying ``ToolHost`` (exposing
            ``available_tools`` and ``policy.allowed_commands``).

    Returns:
        Newline-delimited system prompt string.
    """
    lines = [
        "You are a coding agent. Inspect the workspace before editing it.",
        "Reply with exactly one JSON object and no markdown.",
        'Finish with: {"final":"brief summary"}',
        "Available actions:",
    ]
    # Advertise only tools permitted by the workspace policy so the model
    # never sees instructions for disabled capabilities.
    tools = workspace.available_tools
    for spec in TOOL_SPECS:
        if spec.name in tools:
            lines.append(spec.prompt_example)
    if "write_file" in tools or "edit_file" in tools:
        lines.append("Read an existing file before changing it.")
    if "run_command" in tools and workspace.policy.allowed_commands:
        lines.append("The operator allowed only these exact command arrays:")
        lines.extend(
            json.dumps(list(command)) for command in workspace.policy.allowed_commands
        )
    lines.extend(
        [
            "Paths must be relative to the workspace.",
            "Keep changes small and never invent file contents.",
        ]
    )
    return "\n".join(lines)
