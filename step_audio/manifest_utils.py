"""Dependency-free manifest helpers used by the Step training job."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row is not an object: {path}:{line_no}")
            rows.append(value)
    return rows


def apply_sampling_plan(rows: list[dict[str, Any]], plan: Path | None) -> list[dict[str, Any]]:
    if plan is None:
        return rows
    by_id = {str(row["sample_id"]): row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate sample_id in input manifest")
    output: list[dict[str, Any]] = []
    for item in read_jsonl(plan):
        sample_id = str(item.get("sample_id", ""))
        if sample_id not in by_id:
            raise KeyError(f"sampling plan references missing sample_id: {sample_id}")
        output.append(by_id[sample_id])
    if not output:
        raise ValueError(f"sampling plan is empty: {plan}")
    return output


def resolve_audio(package_root: Path, row: dict[str, Any]) -> Path:
    audio = Path(str(row["audio"]))
    return (audio if audio.is_absolute() else package_root / audio).resolve(strict=True)


def smoke_subset(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if count >= len(rows):
        return rows
    from collections import defaultdict, deque

    buckets = defaultdict(deque)
    for row in rows:
        buckets[row["dataset"]].append(row)
    selected = []
    while len(selected) < count:
        for dataset in sorted(buckets):
            if buckets[dataset] and len(selected) < count:
                selected.append(buckets[dataset].popleft())
    return selected


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
