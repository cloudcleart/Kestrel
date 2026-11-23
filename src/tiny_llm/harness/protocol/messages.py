"""Harness protocol message types and initial conversation construction."""

from collections.abc import Callable

# Single chat turn dictionary with "role" and "content" keys.
Message = dict[str, str]
# Single-step model callback: maps the current message history to one raw text response.
Generate = Callable[[list[Message]], str]


def initial_messages(task: str, system_prompt: str) -> list[Message]:
    """Create the durable beginning of an agent conversation."""

    if not task.strip():
        raise ValueError("task must not be empty")
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": task},
    ]
