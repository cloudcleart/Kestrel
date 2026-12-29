"""Per-engine scheduling policy shared by online and offline generation."""

from collections import OrderedDict
from typing import Any, NamedTuple

from ..runtime.native import load_core


class DecodeRow(NamedTuple):
    """Committed scalar state for one occupied slot, in PyO3 tuple order."""

    offset: int
    token: int
    completed: int = 0
    max_tokens: int | None = None
    reserved: int = 0
    unacked: int = 0
    window: int | None = None
    terminal: bool = False


class PythonScheduler:
    """Reference policy with an O(1) FIFO and optional stateful decode slots."""

    def __init__(
        self, max_seq_len: int, prefill_step: int, max_batch_size: int = 0
    ):
        """Set the context, chunk and slot limits for this engine."""
        if max_seq_len <= 0 or prefill_step <= 0:
            raise ValueError("max_seq_len and prefill_step must be positive")
        if max_batch_size < 0:
            raise ValueError("max_batch_size must be non-negative")
        self.max_seq_len = max_seq_len
        self.prefill_step = prefill_step
        self._queue: OrderedDict[str, Any] = OrderedDict()
        # Mutable per-slot state in DecodeRow order:
        # [offset, token, completed, max_tokens, reserved, unacked, window, terminal]
        self._slots: list[list[Any] | None] = [None] * max_batch_size

    def __len__(self) -> int:
        """Return the number of requests awaiting admission."""
        return len(self._queue)

    def enqueue(self, request_id: str, payload: Any) -> None:
        """Queue a payload whose ID was validated by the engine."""
        self._queue[request_id] = payload

    def cancel(self, request_id: str) -> bool:
        """Remove a queued request if present."""
        return self._queue.pop(request_id, None) is not None

    def clear(self) -> None:
        """Release all waiting requests."""
        self._queue.clear()

    def admit(self, prefill_busy: bool) -> Any:
        """Admit the oldest request when the single prefill lane is idle."""
        if prefill_busy or not self._queue:
            return None
        return self._queue.popitem(last=False)[1]

    def chunk_end(self, offset: int, prompt_len: int) -> int:
        """Return the exclusive end of the next uncached prompt slice."""
        if not 0 <= offset < prompt_len <= self.max_seq_len:
            raise ValueError("expected offset < prompt length <= max_seq_len")
        return min(offset + self.prefill_step, prompt_len)

    def free_slot(self, occupied: list[bool]) -> int | None:
        """Select the first vacant slot or wait for a decode to finish."""
        return occupied.index(False) if False in occupied else None

    def admit_slot(
        self,
        offset: int,
        token: int,
        completed: int = 0,
        max_tokens: int | None = None,
        reserved: int = 0,
        unacked: int = 0,
        window: int | None = None,
        terminal: bool = False,
    ) -> int | None:
        """Bind a promoted request into the first free decode slot."""
        for slot, entry in enumerate(self._slots):
            if entry is None:
                self._slots[slot] = [
                    offset,
                    token,
                    completed,
                    max_tokens,
                    reserved,
                    unacked,
                    window,
                    terminal,
                ]
                return slot
        return None

    def release_slot(self, slot: int) -> None:
        """Clear a decode slot after completion or cancellation."""
        if 0 <= slot < len(self._slots):
            self._slots[slot] = None

    def clear_slots(self) -> None:
        """Clear all tracked decode slots."""
        for slot in range(len(self._slots)):
            self._slots[slot] = None

    def reserve_slots(self, slots: list[int]) -> None:
        """Increment reserved lookahead steps for submitted decode slots."""
        for slot in slots:
            entry = self._slots[slot]
            if entry is not None:
                entry[4] += 1

    def unreserve_slots(self, slots: list[int]) -> None:
        """Decrement reserved lookahead steps after async decode completes."""
        for slot in slots:
            entry = self._slots[slot]
            if entry is not None and entry[4] > 0:
                entry[4] -= 1

    def ack_slot(self, slot: int, count: int) -> None:
        """Apply downstream delivery credit to an occupied decode slot."""
        entry = self._slots[slot]
        if entry is not None:
            entry[5] = max(0, entry[5] - count)

    def update_slot(
        self,
        slot: int,
        offset: int,
        token: int,
        completed: int,
        unacked: int,
        terminal: bool,
    ) -> None:
        """Commit post-step scalar state for an occupied decode slot."""
        entry = self._slots[slot]
        if entry is not None:
            entry[0] = offset
            entry[1] = token
            entry[2] = completed
            entry[5] = unacked
            entry[7] = terminal

    def _can_reserve_entry(self, entry: list[Any]) -> bool:
        """Return whether one stateful slot entry can schedule a decode step."""
        offset, _, completed, max_tokens, reserved, unacked, window, terminal = entry
        if terminal or offset + 1 >= self.max_seq_len:
            return False
        if max_tokens is not None and completed + reserved >= max_tokens:
            return False
        if window is not None and unacked + reserved >= window:
            return False
        return True

    def has_runnable_decode(self) -> bool:
        """Return True if at least one occupied slot can run a decode step."""
        return any(
            entry is not None and self._can_reserve_entry(entry)
            for entry in self._slots
        )

    def plan_decode_slots(self) -> tuple[list[int], list[int], list[int]]:
        """Plan one decode batch directly from tracked slot state."""
        n = len(self._slots)
        slots = []
        tokens = [0] * n
        offsets = [0] * n
        for slot, entry in enumerate(self._slots):
            if entry is None or not self._can_reserve_entry(entry):
                continue
            slots.append(slot)
            tokens[slot] = entry[1]
            offsets[slot] = entry[0]
        return slots, tokens, offsets

    def plan_decode(
        self, rows: list[DecodeRow | None]
    ) -> tuple[list[int], list[int], list[int]]:
        """Build a fixed-width batch while respecting credit and token budgets.

        Args:
            rows: Slot-ordered snapshots, with None for vacant slots.

        Returns:
            Runnable indices, padded input tokens and padded positions.
        """
        slots = []
        tokens = [0] * len(rows)
        offsets = [0] * len(rows)
        for slot, row in enumerate(rows):
            if row is None or row.terminal or row.offset + 1 >= self.max_seq_len:
                continue
            if (
                row.max_tokens is not None
                and row.completed + row.reserved >= row.max_tokens
            ):
                continue
            if row.window is not None and row.unacked + row.reserved >= row.window:
                continue
            slots.append(slot)
            tokens[slot] = row.token
            offsets[slot] = row.offset
        return slots, tokens, offsets


def make_scheduler(
    backend: str, max_seq_len: int, prefill_step: int, max_batch_size: int = 0
):
    """Create an independent scheduler without importing Rust by default.

    Args:
        backend: Either python or rust, independent of the KV page backend.
        max_seq_len: Total context limit including generated tokens.
        prefill_step: Maximum number of prompt tokens per tick.
        max_batch_size: Number of stateful decode slots managed by the scheduler.

    Returns:
        A Python or PyO3 scheduler with an empty admission queue.

    Raises:
        ValueError: The selected backend or limits are invalid.
        ImportError: The requested extension is missing or stale.
    """
    if backend == "python":
        return PythonScheduler(max_seq_len, prefill_step, max_batch_size)
    if backend != "rust":
        raise ValueError("scheduler_backend must be 'python' or 'rust'")
    core = load_core()
    scheduler_cls = getattr(core, "Scheduler", None)
    if scheduler_cls is None or not hasattr(scheduler_cls, "plan_decode_slots"):
        raise ImportError("Rebuild the kestrel_core extension for Rust scheduling")
    return scheduler_cls(max_seq_len, prefill_step, max_batch_size)
