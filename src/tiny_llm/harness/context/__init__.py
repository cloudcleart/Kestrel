"""Harness context: transcript compaction backed by verified effect receipts."""

from .compaction import CompactionResult, compact_completed_interactions

__all__ = [
    "CompactionResult",
    "compact_completed_interactions",
]
