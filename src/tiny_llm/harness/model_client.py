"""Model adapters connecting the agent harness to runtime and serving backends."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
from typing import TYPE_CHECKING, Any
import urllib.request

from .protocol.messages import Generate, Message

if TYPE_CHECKING:
    from ..serving.engine import ServingEngine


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


def make_serving_generator(
    engine: ServingEngine,
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    stop: tuple[str, ...] = (),
    enable_thinking: bool = False,
) -> Generate:
    """
    Builds a harness ``Generate`` callback backed by an in-process ``ServingEngine``.

    Args:
        engine: Active ``ServingEngine`` instance.
        max_tokens: Positive maximum completion tokens per agent step.
        temperature: Sampling temperature (``0.0`` for deterministic greedy decoding).
        top_p: Optional nucleus sampling threshold in ``(0, 1]``.
        top_k: Optional positive top-k candidate cutoff.
        stop: Optional stop sequences halting generation early.
        enable_thinking: Whether to enable model thinking tokens in the chat template.

    Returns:
        Callable ``(messages: list[Message]) -> str`` compatible with ``run_agent``.
    """
    from ..serving.engine import SamplingParams

    params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        stop=stop,
    )

    def generate(messages: list[Message]) -> str:
        result = engine.generate_chat(
            messages,
            params,
            enable_thinking=enable_thinking,
        )
        return result.text

    return generate


def make_http_chat_generator(
    base_url: str,
    *,
    model: str = "tiny-llm",
    max_tokens: int = 256,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    timeout: float = 60.0,
) -> Generate:
    """
    Builds a harness ``Generate`` callback targeting an OpenAI-compatible HTTP server.

    Args:
        base_url: Server base URL (e.g. ``"http://127.0.0.1:8000"``).
        model: Model identifier sent in the request payload.
        max_tokens: Positive maximum completion tokens per agent step.
        temperature: Sampling temperature.
        enable_thinking: Whether to request thinking mode from the server.
        timeout: HTTP socket timeout in seconds.

    Returns:
        Callable ``(messages: list[Message]) -> str`` compatible with ``run_agent``.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    endpoint = base_url.rstrip("/") + "/v1/chat/completions"

    def generate(messages: list[Message]) -> str:
        body = json.dumps(
            {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "enable_thinking": enable_thinking,
                "stream": False,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return str(payload["choices"][0]["message"]["content"])

    return generate
