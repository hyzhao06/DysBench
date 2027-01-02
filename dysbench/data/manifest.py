#!/usr/bin/env python3
"""Create an auditable, model-neutral manifest from processed DysBench data.

This stage deliberately does not assign train/dev/test.  It records the
speaker, independent recording group, channel binding and native split so the
split policy can be applied once, separately from model-specific formatting.
It also never copies audio or model weights.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

DATASETS = ("cdsd", "easycall", "torgo", "uaspeech")
LANGUAGE = {"cdsd": "zh", "easycall": "it", "torgo": "en", "uaspeech": "en"}


def parse_filename(value: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for item in value.split("|"):
        if "=" in item:
            key, val = item.split("=", 1)
            fields[key] = val
    return fields


def normalize_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value or "").split())


def independent_group(dataset: str, fields: dict[str, str]) -> str:
    # Keep microphones from the same production together. TORGO trial IDs
    # include speaker and session. UASpeech word IDs need a block identifier.
    if dataset == "cdsd":
        keys = ("speaker", "part", "utterance_id")
    elif dataset == "easycall":
        keys = ("speaker", "session", "source")
    elif dataset == "torgo":
        keys = ("trial_id",)
    else:
        keys = ("speaker", "block", "word_id")
    if any(not fields.get(key) for key in keys):
        raise ValueError(f"missing recording-group field in {dataset}: {fields}")
    return "|".join(f"{key}={fields.get(key, '')}" for key in keys)


def relative_audio(repo_root: Path, dataset: str, value: str) -> tuple[str, Path]:
    supplied = Path(value)
    if supplied.is_absolute():
        resolved = supplied.resolve(strict=True)
        try:
            rel = resolved.relative_to(repo_root)
        except ValueError as exc:
            raise ValueError(f"audio path escapes repository: {resolved}") from exc
    elif supplied.parts[:1] == ("data",):
        rel = supplied
        resolved = (repo_root / rel).resolve(strict=True)
    else:
        rel = Path("data") / "processed" / dataset / supplied
        resolved = (repo_root / rel).resolve(strict=True)
    if not resolved.is_relative_to((repo_root / "data").resolve()):
        raise ValueError("Audio file must be inside the data directory")
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return rel.as_posix(), resolved


def make_row(repo_root: Path, dataset: str, line_no: int, raw: dict[str, str]) -> dict:
    fields = parse_filename(raw["filename"])
    audio, _ = relative_audio(repo_root, dataset, raw["wav"])
    reference = normalize_text(raw.get("transcription", ""))
    if not reference:
        raise ValueError(f"empty reference: {dataset}/metadata.csv:{line_no}")
    speaker = fields.get("speaker", "unknown")
    native_split = fields.get("split", "")
    # The UASpeech split follows the source distribution used for this
    # experiment. Other distributions can use different block partitions.
    if dataset in {"easycall", "uaspeech"} and native_split not in {"train", "validation", "test"}:
        raise ValueError(f"unexpected native split {native_split!r}: {dataset}:{line_no}")
    group = fields.get("group", "unknown")
    if speaker == "unknown" or group not in {"dysarthric", "control"}:
        raise ValueError(f"missing/unknown speaker or clinical group: {dataset}:{line_no}")
    group_key = independent_group(dataset, fields)
    sample_id = hashlib.sha256(f"{dataset}|{audio}".encode()).hexdigest()[:24]
    return {
        "sample_id": f"{dataset}:{sample_id}",
        "dataset": dataset,
        "language": LANGUAGE[dataset],
        "speaker_id": speaker,
        "clinical_group": group,
        "is_disease": group == "dysarthric",
        "native_split": native_split,
        "recording_group": group_key,
        "channel": fields.get("microphone", ""),
        "audio": audio,
        "reference": reference,
        "source_metadata": fields,
    }


def build(repo_root: Path) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    for dataset in DATASETS:
        path = repo_root / "data" / "processed" / dataset / "metadata.csv"
        with path.open(encoding="utf-8", newline="") as handle:
            for line_no, raw in enumerate(csv.DictReader(handle), start=2):
                rows.append(make_row(repo_root, dataset, line_no, raw))

    counts: dict[str, dict] = {}
    for dataset in DATASETS:
        subset = [row for row in rows if row["dataset"] == dataset]
        by_split = defaultdict(Counter)
        for row in subset:
            by_split[row["native_split"] or "none"]["rows"] += 1
            by_split[row["native_split"] or "none"][row["clinical_group"]] += 1
        counts[dataset] = {
            "rows": len(subset),
            "disease_rows": sum(row["is_disease"] for row in subset),
            "control_rows": sum(not row["is_disease"] for row in subset),
            "speakers": len({row["speaker_id"] for row in subset}),
            "independent_groups": len({row["recording_group"] for row in subset}),
            "disease_independent_groups": len(
                {row["recording_group"] for row in subset if row["is_disease"]}
            ),
            "native_split": dict(by_split),
        }
    stats = {
        "schema_version": "dysbench.finetune_common_manifest.v1",
        "status": "candidate_manifest_no_split_assignment",
        "datasets": DATASETS,
        "language": LANGUAGE,
        "total_rows": len(rows),
        "disease_rows": sum(row["is_disease"] for row in rows),
        "control_rows": sum(not row["is_disease"] for row in rows),
        "dataset_counts": counts,
        "audio_path_policy": "repository-relative data/processed paths",
        "split_policy": "not assigned at this stage",
    }
    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    repo_root = args.repo_root.resolve(strict=True)
    output_dir = args.output_dir.resolve()
    rows, stats = build(repo_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "candidate.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    (output_dir / "candidate_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"manifest": str(manifest), **stats}, ensure_ascii=False))


if __name__ == "__main__":
    main()
