"""Model adapter for single-shot agent response generation."""

from collections.abc import Callable, Sequence
from typing import Any

from .protocol.messages import Message


def generate_response(
    model,
    tokenizer,
    messages: list[Message],
    cache_factory: Callable[[], Sequence[Any]],
    max_tokens: int,
    enable_thinking: bool = False,
) -> str:
    """Decode one action with the course model and a fresh cache."""

    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")

    import mlx.core as mx

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    tokens = mx.array([tokenizer.encode(prompt, add_special_tokens=False)])
    caches = list(cache_factory())
    output: list[int] = []
    offset = 0
    try:
        for _ in range(max_tokens):
            logits = model(tokens, offset, caches)
            token = int(mx.argmax(logits[:, -1, :], axis=-1).item())
            if token == tokenizer.eos_token_id:
                break
            output.append(token)
            offset += int(tokens.size)
            tokens = mx.array([[token]])
        return tokenizer.decode(output)
    finally:
        for cache in caches:
            release = getattr(cache, "release", None)
            if release is not None:
                release()
