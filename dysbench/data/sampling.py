#!/usr/bin/env python3
"""Draw a reproducible training schedule shared by all model families.

Sample corpora and then speakers in proportion to the square root of the
number of independent recording groups. Choose groups uniformly and rotate
microphones within each group. Sampling is with replacement. The trainer
makes a single pass through the expanded schedule.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"non-object row: {path}:{line_no}")
                rows.append(value)
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def weighted_choice(rng: random.Random, items: list, weights: list[float]):
    total = sum(weights)
    if total <= 0:
        raise ValueError("sampling weights must have positive total")
    point = rng.random() * total
    for item, weight in zip(items, weights):
        point -= weight
        if point < 0:
            return item
    return items[-1]


def stable_int(value: str) -> int:
    return int(hashlib.sha256(value.encode()).hexdigest()[:12], 16)


def prepare_groups(rows: list[dict], allowed_splits: set[str]):
    usable = [
        row for row in rows if row.get("is_disease") and row.get("research_split") in allowed_splits
    ]
    if not usable:
        raise ValueError("training manifest has no disease rows with research_split=train")
    groups: defaultdict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in usable:
        key = (str(row["dataset"]), str(row["speaker_id"]), str(row["recording_group"]))
        groups[key].append(row)
    dataset_groups: defaultdict[str, defaultdict[str, list[tuple[str, str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for dataset, speaker, group in groups:
        dataset_groups[dataset][speaker].append((dataset, speaker, group))
    datasets = sorted(dataset_groups)
    dataset_group_counts = {
        dataset: sum(len(items) for items in dataset_groups[dataset].values())
        for dataset in datasets
    }
    dataset_weights = [dataset_group_counts[dataset] ** 0.5 for dataset in datasets]
    speakers_by_dataset = {}
    speaker_weights_by_dataset = {}
    groups_by_speaker = {}
    for dataset in datasets:
        speakers = sorted(dataset_groups[dataset])
        speakers_by_dataset[dataset] = speakers
        speaker_weights_by_dataset[dataset] = [
            len(dataset_groups[dataset][speaker]) ** 0.5 for speaker in speakers
        ]
        groups_by_speaker[dataset] = {
            speaker: sorted(dataset_groups[dataset][speaker]) for speaker in speakers
        }
    return (
        usable,
        groups,
        dataset_groups,
        datasets,
        dataset_weights,
        dataset_group_counts,
        speakers_by_dataset,
        speaker_weights_by_dataset,
        groups_by_speaker,
    )


def iter_plan(rows: list[dict], epochs: int, seed: int, allowed_splits: set[str]):
    (
        usable,
        groups,
        dataset_groups,
        datasets,
        dataset_weights,
        dataset_group_counts,
        speakers_by_dataset,
        speaker_weights_by_dataset,
        groups_by_speaker,
    ) = prepare_groups(rows, allowed_splits)
    draw_count = len(groups) * epochs
    rng = random.Random(seed)
    group_draws = Counter()
    for draw_index in range(draw_count):
        dataset = weighted_choice(rng, datasets, dataset_weights)
        speakers = speakers_by_dataset[dataset]
        speaker_weights = speaker_weights_by_dataset[dataset]
        speaker = weighted_choice(rng, speakers, speaker_weights)
        candidate_groups = groups_by_speaker[dataset][speaker]
        group_key = weighted_choice(rng, candidate_groups, [1.0] * len(candidate_groups))
        group_rows = sorted(groups[group_key], key=lambda row: str(row["sample_id"]))
        row = group_rows[
            (group_draws[group_key] + stable_int("|".join(group_key))) % len(group_rows)
        ]
        group_draws[group_key] += 1
        yield {
            "draw_index": draw_index,
            "dataset": dataset,
            "speaker_id": speaker,
            "recording_group": group_key[2],
            "channel": row.get("channel", ""),
            "sample_id": row["sample_id"],
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=260905)
    parser.add_argument(
        "--allowed-splits",
        default="train",
        help="comma-separated research_split values to sample (fold train: train; final retrain: train,dev)",
    )
    args = parser.parse_args()
    if args.epochs <= 0:
        raise SystemExit("--epochs must be positive")
    rows = read_jsonl(args.train_manifest)
    allowed_splits = {item.strip() for item in args.allowed_splits.split(",") if item.strip()}
    if not allowed_splits:
        raise SystemExit("--allowed-splits must contain at least one split")
    prepared = prepare_groups(rows, allowed_splits)
    usable, groups, _, datasets, dataset_weights, dataset_group_counts, *_ = prepared
    exposure = Counter()
    unique_sample_ids: set[str] = set()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for plan in iter_plan(rows, args.epochs, args.seed, allowed_splits):
            handle.write(json.dumps(plan, ensure_ascii=False, sort_keys=True) + "\n")
            exposure[plan["dataset"]] += 1
            unique_sample_ids.add(plan["sample_id"])
    stats = {
        "schema_version": "dysbench.finetune_sampling_plan.v1",
        "seed": args.seed,
        "equivalent_epochs": args.epochs,
        "allowed_splits": sorted(allowed_splits),
        "candidate_rows": len(usable),
        "independent_groups": len(groups),
        "draw_count": len(groups) * args.epochs,
        "dataset_group_counts": dataset_group_counts,
        "dataset_sqrt_weights": {
            dataset: weight for dataset, weight in zip(datasets, dataset_weights)
        },
        "draws_by_dataset": dict(sorted(exposure.items())),
        "unique_sample_ids_drawn": len(unique_sample_ids),
        "channel_policy": "one channel row per independent recording group draw; group rows rotate deterministically",
    }
    stats_path = args.output.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), **stats}, ensure_ascii=False))


if __name__ == "__main__":
    main()
