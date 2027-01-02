#!/usr/bin/env python3
"""Small, dependency-free helpers shared by the two training launchers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row is not an object: {path}:{line_no}")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def resolve_audio(package_root: Path, row: dict) -> Path:
    value = Path(str(row["audio"]))
    path = value if value.is_absolute() else package_root / value
    path = path.resolve(strict=True)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def apply_sampling_plan(rows: list[dict], plan_path: Path | None) -> list[dict]:
    """Return rows in common draw-plan order, allowing repeated draws."""

    if plan_path is None:
        return rows
    by_id = {str(row["sample_id"]): row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate sample_id in input manifest")
    result: list[dict] = []
    for draw in read_jsonl(plan_path):
        sample_id = str(draw.get("sample_id", ""))
        if sample_id not in by_id:
            raise KeyError(f"sampling plan references missing sample_id: {sample_id}")
        result.append(by_id[sample_id])
    if not result:
        raise ValueError(f"sampling plan is empty: {plan_path}")
    return result


def smoke_subset(rows: list[dict], limit: int | None) -> list[dict]:
    """Round-robin datasets for a small diagnostic dev view."""
    if not limit or limit >= len(rows):
        return rows
    from collections import defaultdict, deque

    buckets = defaultdict(deque)
    for row in rows:
        buckets[row["dataset"]].append(row)
    selected = []
    while len(selected) < limit:
        for dataset in sorted(buckets):
            if buckets[dataset] and len(selected) < limit:
                selected.append(buckets[dataset].popleft())
    return selected


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()
