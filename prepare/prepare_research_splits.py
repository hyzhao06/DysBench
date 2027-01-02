#!/usr/bin/env python3
"""Turn the common candidate manifest into deterministic research splits.

The script keeps native test speakers protected, creates an explicit held-out
speaker set for CDSD/TORGO, and assigns only the remaining disease speakers to
five training-pool folds. Healthy rows are never train data and are written to
``control_eval.jsonl``. No audio is copied by this script.

Training and validation exclude complete groups if a recording exceeds
30 seconds or duplicates another group. The held-out partitions are fixed.
EasyCall validation speakers enter training only for the final fit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

DATASETS = ("cdsd", "easycall", "torgo", "uaspeech")
NO_NATIVE_SPLIT = {"cdsd", "torgo"}


def stable_key(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"manifest row is not an object: {path}:{line_no}")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def choose_external_speakers(rows: list[dict], fraction: float) -> set[str]:
    """Choose a deterministic near-target speaker subset by row count.

    A hash-ordered initial subset is improved by deterministic pair swaps. The
    result is speaker-disjoint, approximately fraction of rows, and does not
    depend on a model's errors.
    """

    by_speaker: defaultdict[str, int] = defaultdict(int)
    for row in rows:
        by_speaker[str(row["speaker_id"])] += 1
    speakers = sorted(by_speaker, key=lambda s: stable_key(s))
    if not speakers:
        return set()
    k = max(1, round(len(speakers) * fraction))
    selected = set(speakers[:k])
    target = sum(by_speaker.values()) * fraction
    while True:
        current_error = abs(sum(by_speaker[s] for s in selected) - target)
        best: tuple[float, str, str] | None = None
        for out in sorted(selected, key=lambda s: stable_key(s)):
            for incoming in speakers:
                if incoming in selected:
                    continue
                proposal = selected - {out} | {incoming}
                error = abs(sum(by_speaker[s] for s in proposal) - target)
                candidate = (error, stable_key(out, incoming), incoming)
                if error < current_error and (best is None or candidate < best):
                    best = candidate
                    best_out = out
        if best is None:
            return selected
        selected.remove(best_out)
        selected.add(best[2])


def assign_balanced_folds(rows: list[dict], n_folds: int) -> dict[str, int]:
    # Assign whole speakers to the smallest fold to balance recording counts.
    by_speaker: defaultdict[str, int] = defaultdict(int)
    for row in rows:
        by_speaker[str(row["speaker_id"])] += 1
    totals = [0] * n_folds
    assignment: dict[str, int] = {}
    ordered = sorted(by_speaker, key=lambda s: (-by_speaker[s], stable_key(s)))
    for speaker in ordered:
        fold = min(range(n_folds), key=lambda index: (totals[index], index))
        assignment[speaker] = fold
        totals[fold] += by_speaker[speaker]
    return assignment


def set_annotation(row: dict, split: str, cv_fold: int | None, outer_test: bool = False) -> dict:
    value = dict(row)
    value["research_split"] = split
    value["cv_fold"] = cv_fold
    value["outer_test"] = outer_test
    return value


def build_assignments(
    rows: list[dict],
    n_folds: int,
    outer_fraction: float,
    excluded_ids: dict[str, str] | None = None,
) -> tuple[list[dict], dict]:
    excluded_ids = excluded_ids or {}
    annotated: list[dict] = []
    policy: dict = {
        "n_folds": n_folds,
        "outer_test_fraction_by_rows": outer_fraction,
        "native_test_policy": "EasyCall/UASpeech native test is always test",
        "control_policy": "all healthy rows are control_eval and never train",
        "non_native_policy": "CDSD/TORGO disease speakers get fixed outer test, remainder get CV dev folds",
        "external_test_speakers": {},
        "cv_speakers": {},
        "training_audio_policy": "exclude recording groups with any audio >30s or identical bytes in another recording group; preserve frozen test/control",
    }

    for dataset in DATASETS:
        subset = [row for row in rows if row["dataset"] == dataset]
        disease = [row for row in subset if row["is_disease"]]
        controls = [row for row in subset if not row["is_disease"]]
        outer_speakers: set[str] = set()
        if dataset in NO_NATIVE_SPLIT:
            outer_speakers = choose_external_speakers(disease, outer_fraction)
        policy["external_test_speakers"][dataset] = sorted(outer_speakers)
        # Only native TRAIN speakers participate in CV balancing. Including
        # held-out test/validation speakers can consume an entire fold slot.
        remaining = [
            row
            for row in disease
            if str(row["speaker_id"]) not in outer_speakers
            and row["sample_id"] not in excluded_ids
            and (dataset in NO_NATIVE_SPLIT or row["native_split"] == "train")
        ]
        fold_map = assign_balanced_folds(remaining, n_folds)
        policy["cv_speakers"][dataset] = dict(sorted(fold_map.items()))

        for row in controls:
            annotated.append(set_annotation(row, "control_eval", None, False))
        for row in disease:
            speaker = str(row["speaker_id"])
            if speaker in outer_speakers:
                annotated.append(set_annotation(row, "test", None, True))
            elif row["sample_id"] in excluded_ids and row.get("native_split") != "test":
                value = set_annotation(row, "excluded_train", None, False)
                value["exclusion_reason"] = excluded_ids[row["sample_id"]]
                annotated.append(value)
            elif dataset not in NO_NATIVE_SPLIT:
                native = str(row.get("native_split") or "")
                if native == "test":
                    annotated.append(set_annotation(row, "test", None, True))
                elif native == "validation":
                    annotated.append(set_annotation(row, "dev", None, False))
                elif native == "train":
                    annotated.append(set_annotation(row, "train", fold_map.get(speaker), False))
                else:
                    raise ValueError(f"native split missing for {dataset}:{row['sample_id']}")
            else:
                if speaker not in fold_map:
                    raise ValueError(f"unassigned disease speaker {dataset}:{speaker}")
                annotated.append(set_annotation(row, "train", fold_map[speaker], False))
    return annotated, policy


def validate(rows: list[dict], n_folds: int) -> None:
    by_sample: dict[str, dict] = {}
    for row in rows:
        sample_id = str(row["sample_id"])
        if sample_id in by_sample:
            raise ValueError(f"duplicate sample_id: {sample_id}")
        by_sample[sample_id] = row
    for dataset in DATASETS:
        by_speaker: defaultdict[str, set[str]] = defaultdict(set)
        for row in rows:
            if row["dataset"] != dataset or not row["is_disease"]:
                continue
            by_speaker[str(row["speaker_id"])].add(str(row["research_split"]))
        for speaker, splits in by_speaker.items():
            splits.discard("excluded_train")
            if len(splits) > 1 and splits != {"train", "dev"}:
                raise ValueError(f"speaker leakage in {dataset}:{speaker}: {sorted(splits)}")
        for row in rows:
            if row["dataset"] != dataset or row["research_split"] != "train":
                continue
            if not row["is_disease"]:
                raise ValueError(f"healthy row entered train: {row['sample_id']}")
        fold_values = {
            int(row["cv_fold"])
            for row in rows
            if row["dataset"] == dataset
            and row["research_split"] in {"train", "dev"}
            and row["cv_fold"] is not None
        }
        if dataset in NO_NATIVE_SPLIT and not fold_values.issubset(set(range(n_folds))):
            raise ValueError(f"invalid fold values for {dataset}: {sorted(fold_values)}")


def stats(rows: list[dict], policy: dict, n_folds: int) -> dict:
    result: dict = {
        "schema_version": "dysbench.finetune_research_splits.v1",
        "split_policy": policy,
        "total_rows": len(rows),
        "research_split_rows": {},
        "dataset_rows": {},
        "speakers": {},
        "fold_rows": {},
    }
    for row in rows:
        result["research_split_rows"][row["research_split"]] = (
            result["research_split_rows"].get(row["research_split"], 0) + 1
        )
        ds = row["dataset"]
        result["dataset_rows"].setdefault(ds, {}).setdefault(row["research_split"], 0)
        result["dataset_rows"][ds][row["research_split"]] += 1
        result["speakers"].setdefault(ds, {}).setdefault(row["research_split"], set()).add(
            row["speaker_id"]
        )
        if row["research_split"] == "train" and row["cv_fold"] is not None:
            fold = str(row["cv_fold"])
            result["fold_rows"].setdefault(ds, {}).setdefault(fold, 0)
            result["fold_rows"][ds][fold] += 1
    for ds in result["speakers"]:
        for split in result["speakers"][ds]:
            result["speakers"][ds][split] = sorted(result["speakers"][ds][split])
    result["n_folds"] = n_folds
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--outer-test-fraction", type=float, default=0.20)
    parser.add_argument(
        "--audio-inventory", type=Path, help="required for the delivered 30-second training policy"
    )
    args = parser.parse_args()
    if args.n_folds < 3:
        raise SystemExit("--n-folds must be at least 3")
    if not 0.05 <= args.outer_test_fraction <= 0.5:
        raise SystemExit("--outer-test-fraction must be between 0.05 and 0.5")
    rows = read_jsonl(args.candidate)
    inventory_path = args.audio_inventory or args.candidate.parent.parent / "audio_inventory.jsonl"
    inventory = read_jsonl(inventory_path)
    if {r["sample_id"] for r in inventory} != {r["sample_id"] for r in rows}:
        raise ValueError("audio inventory/candidate coverage differs")
    long_ids = {r["sample_id"] for r in inventory if r["duration_seconds"] > 30}
    excluded_groups = {
        (r["dataset"], r["recording_group"]) for r in rows if r["sample_id"] in long_ids
    }
    by_id = {r["sample_id"]: r for r in rows}
    hash_groups = defaultdict(set)
    for record in inventory:
        row = by_id[record["sample_id"]]
        hash_groups[record["sha256"]].add((row["dataset"], row["recording_group"]))
    ambiguous_groups = set().union(*(groups for groups in hash_groups.values() if len(groups) > 1))
    excluded_ids = {}
    for row in rows:
        group = (row["dataset"], row["recording_group"])
        reasons = []
        if group in excluded_groups:
            reasons.append("group_has_audio_gt_30s_no_segment_alignment")
        if group in ambiguous_groups:
            reasons.append("identical_audio_in_distinct_recording_groups")
        if reasons:
            excluded_ids[row["sample_id"]] = ";".join(reasons)
    annotated, policy = build_assignments(
        rows, args.n_folds, args.outer_test_fraction, excluded_ids
    )
    validate(annotated, args.n_folds)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "annotated.jsonl", annotated)
    write_jsonl(
        output_dir / "final_train.jsonl",
        (r for r in annotated if r["research_split"] in {"train", "dev"}),
    )
    write_jsonl(
        output_dir / "final_test.jsonl", (r for r in annotated if r["research_split"] == "test")
    )
    write_jsonl(
        output_dir / "control_eval.jsonl",
        (r for r in annotated if r["research_split"] == "control_eval"),
    )
    write_jsonl(
        output_dir / "excluded_train.jsonl",
        (r for r in annotated if r["research_split"] == "excluded_train"),
    )
    audio_by_id = {r["sample_id"]: r for r in inventory}
    quality_flags = []
    for row in annotated:
        if row["research_split"] not in {"test", "control_eval"}:
            continue
        reasons = []
        duration = audio_by_id[row["sample_id"]]["duration_seconds"]
        if duration > 30:
            reasons.append("long_audio_gt_30_seconds")
        if (row["dataset"], row["recording_group"]) in ambiguous_groups:
            reasons.append("identical_audio_bytes_in_another_recording_group")
        if reasons:
            quality_flags.append(dict(row, quality_issues=reasons, duration_seconds=duration))
    write_jsonl(output_dir / "eval_quality_flags.jsonl", quality_flags)
    for fold in range(args.n_folds):
        fold_dir = output_dir / f"fold-{fold}"
        train_rows = [
            set_annotation(r, "train", r["cv_fold"])
            for r in annotated
            if r["research_split"] == "train" and r["cv_fold"] != fold
        ]
        dev_rows = [
            set_annotation(r, "dev", r["cv_fold"])
            for r in annotated
            if (r["research_split"] == "dev")
            or (r["research_split"] == "train" and r["cv_fold"] == fold)
        ]
        write_jsonl(fold_dir / "train.jsonl", train_rows)
        write_jsonl(fold_dir / "dev.jsonl", dev_rows)
    payload = stats(annotated, policy, args.n_folds)
    (output_dir / "split_stats.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "speaker_assignment.json").write_text(
        json.dumps(policy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "rows": len(annotated),
                "output_dir": str(output_dir),
                "research_split_rows": payload["research_split_rows"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
