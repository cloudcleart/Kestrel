"""Model adapter for single-shot agent response generation."""

from collections.abc import Callable, Sequence
from typing import Any

from .protocol.messages import Message


def generate_response(
    model: Any,
    tokenizer: Any,
    messages: list[Message],
    cache_factory: Callable[[], Sequence[Any]],
    max_tokens: int,
    enable_thinking: bool = False,
) -> str:
    """
    Renders a chat conversation and greedily decodes one bounded agent response.

    Delegates the underlying prefill/decode loop and cache lifecycle management
    to ``tiny_llm.runtime.generate.generate_tokens``.

    Args:
        model: Model callable accepting ``(tokens, offset, caches)``.
        tokenizer: Tokenizer exposing ``apply_chat_template``, ``encode``,
            ``decode``, and ``eos_token_id``.
        messages: Conversation history formatted as ``{"role", "content"}`` dicts.
        cache_factory: Factory returning a fresh per-layer KV cache sequence.
        max_tokens: Positive upper bound on generated response tokens.
        enable_thinking: Whether to enable model thinking tokens in the chat template.

    Returns:
        Decoded response text excluding the prompt and EOS token.

    Raises:
        ValueError: If ``max_tokens`` is not positive.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")

    # Import lazily so standalone harness imports do not pull in MLX or runtime.
    from ..runtime.generate import generate_tokens

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
    output_tokens = generate_tokens(
        model,
        prompt_tokens,
        cache_factory,
        max_tokens=max_tokens,
        eos_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output_tokens)
