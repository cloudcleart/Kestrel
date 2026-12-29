"""Non-blocking Unix domain socket GPU worker serving ``kestrel-gateway``."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import selectors
import socket
import struct
from typing import Any

from ..runtime.paged_kv_cache import OutOfPages
from ..runtime.paged_step import uses_unified_pages
from .engine import GenerationChunk, SamplingParams, ServingEngine

PROTOCOL_VERSION = 1
MAX_FRAME_BYTES = 4 * 1024 * 1024


class ProtocolError(ValueError):
    """Raised when an inbound UDS frame violates wire framing or schema rules."""


def encode_frame(payload: dict[str, Any]) -> bytes:
    """
    Encodes a JSON-serializable control or token message as a u32-BE frame.

    Args:
        payload: Dictionary matching ``kestrel-proto`` message schema.

    Returns:
        Length-prefixed UTF-8 JSON bytes.

    Raises:
        ProtocolError: If serialized bytes are empty or exceed ``MAX_FRAME_BYTES``.
    """
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if not raw or len(raw) > MAX_FRAME_BYTES:
        raise ProtocolError(f"invalid outbound frame size: {len(raw)}")
    return struct.pack(">I", len(raw)) + raw


def pop_frame(buf: bytearray) -> dict[str, Any] | None:
    """
    Extracts one complete framed JSON message from ``buf`` if available.

    Args:
        buf: Mutable byte buffer accumulating raw socket reads.

    Returns:
        Decoded JSON dictionary, or None if more bytes are needed.

    Raises:
        ProtocolError: If the frame length is zero, exceeds ``MAX_FRAME_BYTES``,
            or contains invalid UTF-8 / JSON.
    """
    if len(buf) < 4:
        return None
    (length,) = struct.unpack(">I", buf[:4])
    if length == 0:
        raise ProtocolError("zero-length frame is invalid")
    if length > MAX_FRAME_BYTES:
        raise ProtocolError(f"frame length {length} exceeds max {MAX_FRAME_BYTES}")
    if len(buf) < 4 + length:
        return None
    raw = bytes(buf[4 : 4 + length])
    del buf[: 4 + length]
    try:
        msg = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"invalid JSON frame: {exc}") from exc
    if not isinstance(msg, dict):
        raise ProtocolError("frame payload must be a JSON object")
    return msg


@dataclass
class _RequestBinding:
    """Tracks wire sequence numbers and cumulative acks for one active request."""

    conn: _ClientConn
    conn_gen: int
    client_request_id: str
    engine_request_id: str
    next_seq: int = 1
    last_acked: int = 0


@dataclass
class _ClientConn:
    """Per-gateway UDS connection state inside ``ServingWorker``."""

    sock: socket.socket
    conn_gen: int = 0
    handshake_done: bool = False
    rx_buf: bytearray = field(default_factory=bytearray)
    tx_queue: deque[bytes] = field(default_factory=deque)
    requests: dict[str, _RequestBinding] = field(default_factory=dict)

    def enqueue(self, payload: dict[str, Any]) -> None:
        self.tx_queue.append(encode_frame(payload))


class ServingWorker:
    """
    Single-threaded non-blocking UDS worker wrapping a ``ServingEngine``.

    Accepts framed ``Hello`` / ``Submit`` / ``Ack`` / ``Cancel`` / ``Ping`` /
    ``GetStats`` messages over a Unix domain socket, prioritizes cancellations
    and acks before scheduling new prefill/decode steps, and drains GPU pages
    cleanly on client disconnect or shutdown.
    """

    def __init__(self, engine: ServingEngine, socket_path: str | Path) -> None:
        """
        Initializes a Unix domain socket worker bound to ``socket_path``.

        Args:
            engine: Configured ``ServingEngine`` owning the model and KV pools.
            socket_path: Filesystem path for the listening Unix domain socket.
        """
        self.engine = engine
        self.socket_path = Path(socket_path)
        self._selector = selectors.DefaultSelector()
        self._listen_sock: socket.socket | None = None
        self._conns: dict[int, _ClientConn] = {}
        self._by_engine_id: dict[str, _RequestBinding] = {}
        self._running = False
        self._req_counter = 0

    def start(self) -> None:
        """Binds and begins listening on ``self.socket_path``."""
        if self._listen_sock is not None:
            return
        if self.socket_path.exists():
            self.socket_path.unlink()
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(str(self.socket_path))
        sock.listen(64)
        sock.setblocking(False)
        self._listen_sock = sock
        self._selector.register(sock, selectors.EVENT_READ, data=None)
        self._running = True

    def stop(self) -> None:
        """Requests the main ``serve_forever()`` loop to exit cleanly."""
        self._running = False

    def serve_forever(self, *, idle_timeout: float = 0.01) -> None:
        """
        Runs the non-blocking I/O + scheduler event loop until ``stop()`` is called.

        Args:
            idle_timeout: Selector wait timeout in seconds when no step is runnable.
        """
        self.start()
        try:
            while self._running:
                self.poll_once(idle_timeout=idle_timeout)
        finally:
            self.close()

    def poll_once(self, *, idle_timeout: float = 0.01) -> None:
        """
        Performs one non-blocking I/O poll cycle and advances ``engine.step()`` if runnable.

        Args:
            idle_timeout: Selector timeout used when no request is currently runnable.
        """
        timeout = 0.0 if self.engine.has_runnable_work() else idle_timeout
        for key, mask in self._selector.select(timeout=timeout):
            if key.data is None:
                self._accept_all()
                continue
            conn: _ClientConn = key.data
            if mask & selectors.EVENT_READ:
                if not self._read_conn(conn):
                    continue
            if mask & selectors.EVENT_WRITE:
                self._flush_conn(conn)

        if self.engine.has_runnable_work():
            self._advance_engine()

        # Opportunistically flush newly queued outbound frames right away.
        for conn in list(self._conns.values()):
            if conn.tx_queue:
                self._flush_conn(conn)

    def _accept_all(self) -> None:
        assert self._listen_sock is not None
        while True:
            try:
                client_sock, _ = self._listen_sock.accept()
            except BlockingIOError:
                break
            client_sock.setblocking(False)
            conn = _ClientConn(sock=client_sock)
            self._conns[client_sock.fileno()] = conn
            self._selector.register(client_sock, selectors.EVENT_READ, data=conn)

    def _update_interest(self, conn: _ClientConn) -> None:
        fd = conn.sock.fileno()
        if fd not in self._conns:
            return
        events = selectors.EVENT_READ | (selectors.EVENT_WRITE if conn.tx_queue else 0)
        self._selector.modify(conn.sock, events, data=conn)

    def _close_conn(self, conn: _ClientConn) -> None:
        fd = conn.sock.fileno()
        if fd in self._conns:
            del self._conns[fd]
        try:
            self._selector.unregister(conn.sock)
        except Exception:
            pass
        for binding in list(conn.requests.values()):
            self.engine.cancel(binding.engine_request_id)
            self._by_engine_id.pop(binding.engine_request_id, None)
        conn.requests.clear()
        try:
            conn.sock.close()
        except OSError:
            pass

    def _flush_conn(self, conn: _ClientConn) -> bool:
        while conn.tx_queue:
            chunk = conn.tx_queue[0]
            try:
                sent = conn.sock.send(chunk)
            except BlockingIOError:
                self._update_interest(conn)
                return True
            except OSError:
                self._close_conn(conn)
                return False
            if sent == 0:
                self._close_conn(conn)
                return False
            if sent < len(chunk):
                conn.tx_queue[0] = chunk[sent:]
                self._update_interest(conn)
                return True
            conn.tx_queue.popleft()
        self._update_interest(conn)
        return True

    def _read_conn(self, conn: _ClientConn) -> bool:
        while True:
            try:
                data = conn.sock.recv(16384)
            except BlockingIOError:
                break
            except OSError:
                self._close_conn(conn)
                return False
            if not data:
                self._close_conn(conn)
                return False
            conn.rx_buf.extend(data)

        frames: list[dict[str, Any]] = []
        try:
            while True:
                frame = pop_frame(conn.rx_buf)
                if frame is None:
                    break
                frames.append(frame)
        except ProtocolError as exc:
            conn.enqueue(
                {
                    "type": "error",
                    "conn_gen": conn.conn_gen,
                    "request_id": None,
                    "code": "protocol_error",
                    "message": str(exc),
                }
            )
            self._flush_conn(conn)
            self._close_conn(conn)
            return False

        # Prioritize Cancel/Ack for active requests ahead of new Submit frames,
        # while coalescing Submit+Cancel pairs for the same request_id within one batch
        # so a Cancel can never overtake its own Submit.
        ordered_frames = self._order_inbound_batch(frames)
        for frame in ordered_frames:
            if not self._handle_frame(conn, frame):
                return False
        return True

    @staticmethod
    def _order_inbound_batch(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
        submitted_in_batch: set[str] = set()
        cancelled_in_batch: set[str] = set()
        for frame in frames:
            msg_type = frame.get("type")
            rid = str(frame.get("request_id", ""))
            if msg_type == "submit" and rid:
                submitted_in_batch.add(rid)
            elif msg_type == "cancel" and rid in submitted_in_batch:
                cancelled_in_batch.add(rid)

        filtered: list[dict[str, Any]] = []
        for frame in frames:
            msg_type = frame.get("type")
            rid = str(frame.get("request_id", ""))
            if msg_type in {"submit", "cancel", "ack"} and rid in cancelled_in_batch:
                continue
            filtered.append(frame)

        priority = {"hello": 0, "cancel": 1, "ack": 2, "ping": 3, "get_stats": 4}
        filtered.sort(key=lambda f: priority.get(str(f.get("type", "")), 5))
        return filtered

    def _handle_frame(self, conn: _ClientConn, frame: dict[str, Any]) -> bool:
        msg_type = frame.get("type")
        if msg_type == "hello":
            version = frame.get("protocol_version")
            if version != PROTOCOL_VERSION:
                conn.enqueue(
                    {
                        "type": "error",
                        "conn_gen": int(frame.get("conn_gen", 0)),
                        "request_id": None,
                        "code": "version_mismatch",
                        "message": f"expected protocol version {PROTOCOL_VERSION}, got {version}",
                    }
                )
                self._flush_conn(conn)
                self._close_conn(conn)
                return False
            conn.conn_gen = int(frame.get("conn_gen", 0))
            conn.handshake_done = True
            conn.enqueue(
                {
                    "type": "ready",
                    "protocol_version": PROTOCOL_VERSION,
                    "model_name": self.engine.model_name,
                    "max_seq_len": self.engine.max_seq_len,
                    "max_batch_size": self.engine.max_batch_size,
                    "unified_pages": uses_unified_pages(self.engine.model),
                    "prefix_cache_pages": (
                        self.engine.prefix_cache.max_pages
                        if self.engine.prefix_cache is not None
                        else 0
                    ),
                }
            )
            self._update_interest(conn)
            return True

        if not conn.handshake_done:
            conn.enqueue(
                {
                    "type": "error",
                    "conn_gen": 0,
                    "request_id": None,
                    "code": "protocol_error",
                    "message": "expected hello handshake before sending messages",
                }
            )
            self._flush_conn(conn)
            self._close_conn(conn)
            return False

        if msg_type == "ping":
            conn.enqueue({"type": "pong", "nonce": int(frame.get("nonce", 0))})
            self._update_interest(conn)
            return True

        if msg_type == "get_stats":
            stats = self.engine.stats()
            conn.enqueue({"type": "stats", **stats})
            self._update_interest(conn)
            return True

        if msg_type == "cancel":
            if int(frame.get("conn_gen", -1)) != conn.conn_gen:
                return True
            client_id = str(frame.get("request_id", ""))
            binding = conn.requests.pop(client_id, None)
            if binding is not None:
                self._by_engine_id.pop(binding.engine_request_id, None)
                self.engine.cancel(binding.engine_request_id)
            return True

        if msg_type == "ack":
            if int(frame.get("conn_gen", -1)) != conn.conn_gen:
                return True
            client_id = str(frame.get("request_id", ""))
            ack_seq = int(frame.get("ack_seq", 0))
            binding = conn.requests.get(client_id)
            if binding is not None and ack_seq > binding.last_acked:
                delta = ack_seq - binding.last_acked
                binding.last_acked = ack_seq
                self.engine.ack(binding.engine_request_id, delta)
            return True

        if msg_type == "submit":
            self._handle_submit(conn, frame)
            return True

        conn.enqueue(
            {
                "type": "error",
                "conn_gen": conn.conn_gen,
                "request_id": None,
                "code": "protocol_error",
                "message": f"unknown frame type: {msg_type!r}",
            }
        )
        self._update_interest(conn)
        return True

    def _handle_submit(self, conn: _ClientConn, frame: dict[str, Any]) -> None:
        """Submit an IPC request and bind its engine ID to this connection.

        Args:
            conn: Connection that will receive the generated frames.
            frame: Decoded submit message with token IDs, messages, or a prompt.
        """
        client_id = str(frame.get("request_id", ""))
        if not client_id or client_id in conn.requests:
            conn.enqueue(
                {
                    "type": "error",
                    "conn_gen": conn.conn_gen,
                    "request_id": client_id or None,
                    "code": "invalid_request",
                    "message": f"invalid or duplicate request_id: {client_id!r}",
                }
            )
            self._update_interest(conn)
            return

        try:
            raw_stop = frame.get("stop") or []
            params = SamplingParams(
                max_tokens=int(frame.get("max_tokens", 256)),
                temperature=float(frame.get("temperature", 0.0)),
                top_p=frame.get("top_p"),
                top_k=frame.get("top_k"),
                stop=tuple(raw_stop),
            )
            stream_window = frame.get("stream_window")
            self._req_counter += 1
            engine_id = f"w-{conn.conn_gen}-{self._req_counter}-{client_id}"
            if frame.get("prompt_tokens") is not None:
                tokens = [int(t) for t in frame["prompt_tokens"]]
                self.engine.submit_tokens(
                    tokens,
                    params,
                    request_id=engine_id,
                    stream_window=stream_window,
                    # The gateway decodes IDs. Local stops still require text.
                    detokenize=False,
                )
            elif frame.get("messages") is not None:
                rendered = self.engine.render_chat_prompt(
                    frame["messages"],
                    enable_thinking=bool(frame.get("enable_thinking", False)),
                )
                self.engine.submit(
                    rendered,
                    params,
                    request_id=engine_id,
                    stream_window=stream_window,
                )
            elif frame.get("prompt") is not None:
                self.engine.submit(
                    str(frame["prompt"]),
                    params,
                    request_id=engine_id,
                    stream_window=stream_window,
                )
            else:
                raise ValueError("submit requires prompt_tokens, messages, or prompt")
        except ValueError as exc:
            conn.enqueue(
                {
                    "type": "error",
                    "conn_gen": conn.conn_gen,
                    "request_id": client_id,
                    "code": "invalid_request",
                    "message": str(exc),
                }
            )
            self._update_interest(conn)
            return

        binding = _RequestBinding(
            conn=conn,
            conn_gen=conn.conn_gen,
            client_request_id=client_id,
            engine_request_id=engine_id,
        )
        conn.requests[client_id] = binding
        self._by_engine_id[engine_id] = binding

    def _advance_engine(self) -> None:
        try:
            chunks = self.engine.step()
        except OutOfPages as exc:
            self._fail_after_step_error("capacity_exhausted", str(exc))
            return
        except Exception as exc:
            self._fail_after_step_error("internal_error", str(exc))
            return

        for chunk in chunks:
            self._emit_chunk(chunk)

    def _fail_after_step_error(self, code: str, message: str) -> None:
        # Prefer cancelling only the failing pending prefill so healthy decode slots survive.
        pending = self.engine._pending_prefill
        if pending is not None:
            self._fail_engine_request(pending.request_id, code, message)
            return

        # Failure occurred during decode/batch stepping: fail active requests so the
        # worker never spins infinitely on a broken decode batch.
        active_ids = list(self._by_engine_id.keys())
        for eid in active_ids:
            self._fail_engine_request(eid, code, message)

    def _fail_engine_request(self, engine_id: str, code: str, message: str) -> None:
        self.engine.cancel(engine_id)
        binding = self._by_engine_id.pop(engine_id, None)
        if binding is not None:
            binding.conn.requests.pop(binding.client_request_id, None)
            binding.conn.enqueue(
                {
                    "type": "error",
                    "conn_gen": binding.conn_gen,
                    "request_id": binding.client_request_id,
                    "code": code,
                    "message": message,
                }
            )
            self._update_interest(binding.conn)

    def _emit_chunk(self, chunk: GenerationChunk) -> None:
        binding = self._by_engine_id.get(chunk.request_id)
        if binding is None:
            return
        conn = binding.conn

        if chunk.finish_reason is None:
            seq = binding.next_seq
            binding.next_seq += 1
            conn.enqueue(
                {
                    "type": "token",
                    "conn_gen": binding.conn_gen,
                    "request_id": binding.client_request_id,
                    "seq": seq,
                    "token_id": int(chunk.token_id) if chunk.token_id is not None else 0,
                    "text": chunk.delta_text,
                    "prompt_tokens": chunk.prompt_tokens,
                    "completion_tokens": chunk.completion_tokens,
                }
            )
            self._update_interest(conn)
            return

        # Terminal chunk: if it also carries a final generated token (e.g. max_tokens),
        # emit the Token frame first so gateway-side StopMatcher sees every token uniformly.
        final_text = chunk.delta_text
        if chunk.token_id is not None:
            seq = binding.next_seq
            binding.next_seq += 1
            conn.enqueue(
                {
                    "type": "token",
                    "conn_gen": binding.conn_gen,
                    "request_id": binding.client_request_id,
                    "seq": seq,
                    "token_id": int(chunk.token_id),
                    "text": chunk.delta_text,
                    "prompt_tokens": chunk.prompt_tokens,
                    "completion_tokens": chunk.completion_tokens,
                }
            )
            final_text = ""

        seq = binding.next_seq
        binding.next_seq += 1
        conn.enqueue(
            {
                "type": "finished",
                "conn_gen": binding.conn_gen,
                "request_id": binding.client_request_id,
                "seq": seq,
                "finish_reason": chunk.finish_reason,
                "final_text": final_text,
                "prompt_tokens": chunk.prompt_tokens,
                "completion_tokens": chunk.completion_tokens,
            }
        )
        self._by_engine_id.pop(binding.engine_request_id, None)
        conn.requests.pop(binding.client_request_id, None)
        self._update_interest(conn)

    def close(self) -> None:
        """Closes all client sockets, drains the engine, and removes the socket file."""
        self._running = False
        for conn in list(self._conns.values()):
            self._close_conn(conn)
        if self._listen_sock is not None:
            try:
                self._selector.unregister(self._listen_sock)
            except Exception:
                pass
            try:
                self._listen_sock.close()
            except OSError:
                pass
            self._listen_sock = None
        self.engine.close()
        try:
            if self.socket_path.exists():
                os.unlink(self.socket_path)
        except OSError:
            pass
