"""JSON and JSONL artifact writers for benchmark runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence


def write_json_reports(
    output_dir: Path,
    *,
    environment: dict[str, Any],
    config: dict[str, Any],
    summary: dict[str, Any],
    raw_samples: Sequence[dict[str, Any]],
) -> dict[str, Path]:
    """
    Writes ``environment.json``, ``config.json``, ``summary.json``, and ``raw_samples.jsonl``.

    Args:
        output_dir: Destination directory for this benchmark run.
        environment: Environment and provenance metadata dictionary.
        config: Effective benchmark configuration dictionary.
        summary: Aggregated benchmark results dictionary.
        raw_samples: Sequence of raw per-request records including raw timestamps.

    Returns:
        Mapping from logical artifact name to written ``Path``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    env_path = output_dir / "environment.json"
    cfg_path = output_dir / "config.json"
    summary_path = output_dir / "summary.json"
    raw_path = output_dir / "raw_samples.jsonl"

    env_path.write_text(
        json.dumps(environment, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    cfg_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    with raw_path.open("w", encoding="utf-8") as fh:
        for record in raw_samples:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    return {
        "environment": env_path,
        "config": cfg_path,
        "summary": summary_path,
        "raw_samples": raw_path,
    }
