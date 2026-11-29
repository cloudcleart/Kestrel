"""OpenAI-compatible HTTP serving API built on Python's stdlib ThreadingHTTPServer."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import time
from typing import Any

from .engine import SamplingParams, ServingEngine


def _parse_chat_request(
    payload: Any,
) -> tuple[list[dict[str, str]], SamplingParams, bool, bool]:
    """
    Validates a ``POST /v1/chat/completions`` JSON request body.

    Args:
        payload: Deserialized JSON request body.

    Returns:
        Tuple of ``(messages, sampling_params, stream, enable_thinking)``.

    Raises:
        ValueError: If required fields are missing or have invalid types/values.
    """
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")

    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("messages must be a non-empty list")
    messages: list[dict[str, str]] = []
    for msg in raw_messages:
        if (
            not isinstance(msg, dict)
            or not isinstance(msg.get("role"), str)
            or not msg["role"].strip()
            or not isinstance(msg.get("content"), str)
        ):
            raise ValueError("each message must have string 'role' and 'content' fields")
        messages.append({"role": msg["role"], "content": msg["content"]})

    stream = payload.get("stream", False)
    if not isinstance(stream, bool):
        raise ValueError("stream must be a boolean")

    enable_thinking = payload.get("enable_thinking", False)
    if not isinstance(enable_thinking, bool):
        raise ValueError("enable_thinking must be a boolean")

    raw_stop = payload.get("stop")
    if raw_stop is None:
        stop: tuple[str, ...] = ()
    elif isinstance(raw_stop, str):
        stop = (raw_stop,)
    elif isinstance(raw_stop, list) and all(isinstance(s, str) for s in raw_stop):
        stop = tuple(raw_stop)
    else:
        raise ValueError("stop must be a string or list of strings")

    max_tokens = payload.get("max_tokens", 256)
    temperature = payload.get("temperature", 0.0)
    top_p = payload.get("top_p")
    top_k = payload.get("top_k")

    params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        stop=stop,
    )
    return messages, params, stream, enable_thinking


class _ServingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer subclass carrying a reference to the shared ServingEngine."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        engine: ServingEngine,
    ) -> None:
        self.engine = engine
        super().__init__(server_address, handler_class)


class OpenAIChatHandler(BaseHTTPRequestHandler):
    """
    HTTP request handler implementing ``/health``, ``/v1/models``, and
    ``/v1/chat/completions`` (both non-streaming JSON and SSE streaming).
    """

    server: _ServingHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        """Suppresses default stderr access logs during library/test execution."""
        return

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_error_json(self, status: int, message: str, err_type: str) -> None:
        self._send_json(
            status,
            {"error": {"message": message, "type": err_type}},
        )

    def do_GET(self) -> None:
        """Handles ``GET /health`` and ``GET /v1/models``."""
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {"status": "ok", "model": self.server.engine.model_name},
            )
            return
        if path == "/v1/models":
            self._send_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.server.engine.model_name,
                            "object": "model",
                            "owned_by": "tiny-llm",
                        }
                    ],
                },
            )
            return
        self._send_error_json(
            HTTPStatus.NOT_FOUND, f"unknown endpoint: {path}", "not_found_error"
        )

    def do_POST(self) -> None:
        """Handles ``POST /v1/chat/completions``."""
        path = self.path.split("?", 1)[0]
        if path != "/v1/chat/completions":
            self._send_error_json(
                HTTPStatus.NOT_FOUND, f"unknown endpoint: {path}", "not_found_error"
            )
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length)
            payload = json.loads(raw_body.decode("utf-8"))
            messages, params, stream, enable_thinking = _parse_chat_request(payload)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST, str(error), "invalid_request_error"
            )
            return

        engine = self.server.engine
        created = int(time.time())
        model_id = engine.model_name

        if not stream:
            try:
                result = engine.generate_chat(
                    messages, params, enable_thinking=enable_thinking
                )
            except ValueError as error:
                self._send_error_json(
                    HTTPStatus.BAD_REQUEST, str(error), "invalid_request_error"
                )
                return
            self._send_json(
                HTTPStatus.OK,
                {
                    "id": f"chatcmpl-{result.request_id}",
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": result.text},
                            "finish_reason": result.finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.completion_tokens,
                        "total_tokens": result.prompt_tokens + result.completion_tokens,
                    },
                },
            )
            return

        # Pre-render and validate prompt before committing to a 200 SSE stream header.
        try:
            prompt = engine.render_chat_prompt(
                messages, enable_thinking=enable_thinking
            )
            encoded_prompt = engine.tokenizer.encode(prompt, add_special_tokens=False)
            if not encoded_prompt or len(encoded_prompt) > engine.max_seq_len:
                raise ValueError("prompt length is empty or exceeds max_seq_len")
        except ValueError as error:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST, str(error), "invalid_request_error"
            )
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        try:
            first_chunk = True
            for chunk in engine.stream(prompt, params):
                delta: dict[str, Any] = {}
                if first_chunk:
                    delta["role"] = "assistant"
                    first_chunk = False
                if chunk.delta_text:
                    delta["content"] = chunk.delta_text
                event = {
                    "id": f"chatcmpl-{chunk.request_id}",
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": chunk.finish_reason,
                        }
                    ],
                }
                line = f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode(
                    "utf-8"
                )
                self.wfile.write(line)
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            # Client closed the stream early; generator finally-block cancels request.
            return


def create_http_server(
    engine: ServingEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """
    Creates an OpenAI-compatible ``ThreadingHTTPServer`` backed by ``engine``.

    Args:
        engine: Initialized ``ServingEngine`` serving chat completion requests.
        host: Network interface address to bind (defaults to ``127.0.0.1``).
        port: TCP port to bind; pass ``0`` to let the OS choose an ephemeral port.

    Returns:
        Configured ``ThreadingHTTPServer`` ready for ``serve_forever()``.
    """
    return _ServingHTTPServer((host, port), OpenAIChatHandler, engine)
