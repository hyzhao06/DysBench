#!/usr/bin/env python3
"""Freeze the existing Qwen3 formal batch policy for the fine-tune test set."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any


GROUP_ORDER = (
    ("cdsd", "zh"),
    ("uaspeech", "en"),
    ("easycall", "it"),
    ("torgo", "en"),
    ("germanpd", "de"),
    ("pc_gita", "es"),
)
SHORT_MAX_SECONDS = 8.0
SHORT_BATCH_SIZE = 8


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_number} is not an object")
                rows.append(value)
    return rows


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument(
        "--expected-rows",
        type=int,
        default=52_073,
        help="exact expected manifest size; keeps the formal test default while allowing another frozen cohort",
    )
    args = parser.parse_args()
    if args.workers <= 0 or args.expected_rows <= 0:
        raise ValueError("--workers and --expected-rows must be positive")
    project = args.project_root.resolve(strict=True)
    data_root = (project / "data").resolve(strict=True)
    manifest = args.manifest.resolve(strict=True)
    output = args.output.resolve()
    receipt_path = args.receipt.resolve()
    for path in (output, receipt_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(manifest)
    ids = [str(row["sample_id"]) for row in rows]
    if len(rows) != args.expected_rows or len(ids) != len(set(ids)):
        raise ValueError(
            f"Qwen3 fine-tune evaluation requires {args.expected_rows:,} unique samples"
        )

    import soundfile as sf

    def inspect(item: tuple[int, dict[str, Any]]) -> tuple[int, float]:
        index, row = item
        raw = Path(str(row["audio"]))
        path = (raw if raw.is_absolute() else project / raw).resolve(strict=True)
        if path.is_symlink() or not path.is_relative_to(data_root):
            raise ValueError(f"audio path escaped immutable data root: {path}")
        info = sf.info(path)
        if info.samplerate != 16_000 or info.channels != 1 or info.frames <= 0:
            raise ValueError(f"expected non-empty 16 kHz mono waveform: {path}")
        return index, info.frames / info.samplerate

    durations = [0.0] * len(rows)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for index, duration in executor.map(inspect, enumerate(rows), chunksize=64):
            durations[index] = duration

    grouped: dict[tuple[str, str, str], list[tuple[int, dict[str, Any], float]]] = {}
    for dataset, language in GROUP_ORDER:
        grouped[(dataset, language, "short_le_8s")] = []
        grouped[(dataset, language, "long_gt_8s")] = []
    for index, (row, duration) in enumerate(zip(rows, durations, strict=True)):
        pair = (
            str(row.get("dataset")),
            str(row.get("language", "")).split("-", 1)[0].lower(),
        )
        if pair not in GROUP_ORDER:
            raise ValueError(f"unsupported Qwen3 dataset/language pair: {pair}")
        tier = "short_le_8s" if duration <= SHORT_MAX_SECONDS else "long_gt_8s"
        grouped[(*pair, tier)].append((index, row, duration))

    plan: list[dict[str, Any]] = []
    leaf_index = 0
    group_counts: dict[str, dict[str, int]] = {}
    for dataset, language in GROUP_ORDER:
        key = f"{dataset}/{language}"
        group_counts[key] = {}
        for tier, batch_size in (("short_le_8s", SHORT_BATCH_SIZE), ("long_gt_8s", 1)):
            values = grouped[(dataset, language, tier)]
            group_counts[key][tier] = len(values)
            for start in range(0, len(values), batch_size):
                leaf = values[start : start + batch_size]
                for leaf_position, (manifest_index, row, duration) in enumerate(leaf):
                    plan.append(
                        {
                            "schema_version": "audiobench.qwen3_finetune_eval_plan_row.v1",
                            "sample_id": str(row["sample_id"]),
                            "manifest_index": manifest_index,
                            "dataset": dataset,
                            "language": language,
                            "duration_seconds": duration,
                            "tier": tier,
                            "leaf_index": leaf_index,
                            "leaf_position": leaf_position,
                            "leaf_size": len(leaf),
                        }
                    )
                leaf_index += 1
    if len(plan) != len(rows) or {row["sample_id"] for row in plan} != set(ids):
        raise RuntimeError("Qwen3 evaluation plan coverage changed")
    temporary = output.with_suffix(output.suffix + f".tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in plan:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(output)
    receipt = {
        "schema_version": "audiobench.qwen3_finetune_eval_plan.v1",
        "status": "complete",
        "created_at": utc_now(),
        "manifest": str(manifest),
        "manifest_sha256": sha256(manifest),
        "rows": len(plan),
        "expected_rows": args.expected_rows,
        "unique_sample_ids": len({row["sample_id"] for row in plan}),
        "leaves": leaf_index,
        "plan": str(output),
        "plan_sha256": sha256(output),
        "policy": {
            "schema_version": "audiobench.qwen3_batch_policy.v1",
            "group_order": [
                {"dataset": dataset, "language": language} for dataset, language in GROUP_ORDER
            ],
            "tiers": [
                {"tier_id": "short_le_8s", "max_duration_sec": 8.0, "batch_size": 8},
                {"tier_id": "long_gt_8s", "max_duration_sec": None, "batch_size": 1},
            ],
            "within_group_order": "manifest_order",
            "split_policy": "stable_binary_v1",
        },
        "group_counts": group_counts,
    }
    write_json(receipt_path, receipt)
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
