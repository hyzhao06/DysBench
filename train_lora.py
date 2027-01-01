"""Generate a source-specific draw plan and dispatch a single training run."""

import argparse
import csv
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
from prepare.make_sampling_plan import iter_plan, read_jsonl, write_jsonl

HERE = Path(__file__).resolve().parent
SOURCES = ("cdsd", "easycall", "torgo", "uaspeech")


def select(rows, source):
    ids = set()
    selected = []
    for row in rows:
        if (
            row["dataset"] not in SOURCES
            or not row["is_disease"]
            or row.get("outer_test")
            or row["research_split"] not in ("train", "dev")
        ):
            raise ValueError("Expected only eligible core training and development rows")
        if row["sample_id"] in ids:
            raise ValueError("Duplicate sample ID")
        ids.add(row["sample_id"])
        if source == "pooled" or source == row["dataset"]:
            selected.append(row)
    if not selected:
        raise ValueError("No training examples for source")
    return selected


def recipe(model, source):
    with (HERE / "configs/training.csv").open(encoding="utf8") as stream:
        (result,) = [
            row
            for row in csv.DictReader(stream)
            if row["model"] == model
            and row["train_dataset"] == ("joint" if source == "pooled" else source)
        ]
    return result


def command(model, source, root, base, path, draws):
    spec = recipe(model, source)
    batch = spec["per_device_batch_size"]
    accum = spec["gradient_accumulation"]
    common = [
        "--model-path",
        base,
        "--train-manifest",
        path / "train.jsonl",
        "--sampling-plan",
        path / "draws.jsonl",
    ]
    dest = path / "final"
    if model == "phi4":
        args = [
            HERE / "phi4/train.py",
            "--root",
            root,
            "--stage",
            "final" if source == "pooled" else "single-dataset",
            "--output",
            dest,
            "--micro-batch",
            batch,
        ]
    else:
        common += [
            "--package-root",
            root,
            "--output-dir",
            dest,
            "--per-device-batch-size",
            batch,
            "--gradient-accumulation-steps",
            accum,
        ]
        if model in ("qwen25", "qwen3"):
            steps = math.ceil(draws / (int(batch) * int(accum)))
            args = [
                HERE / "train/train_qwen25_lora.py",
                "--model-type",
                "qwen3_omni" if model == "qwen3" else "qwen2_5_omni",
                "--execute",
                "--expected-full-steps",
                steps,
                "--max-steps",
                steps,
            ]
        else:
            args = [
                HERE
                / (
                    "step_audio/train_step_audio_lora.py"
                    if model == "step_audio"
                    else "train/train_whisper_lora.py"
                ),
                "--bf16",
            ]
    return [sys.executable, *map(str, args + common)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", choices=("whisper", "qwen25", "qwen3", "phi4", "step_audio"), required=True
    )
    p.add_argument("--source", choices=(*SOURCES, "pooled"), required=True)
    for k in ("root", "base", "train", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--execute", action="store_true", help="Start training after preparing the plan")
    a = p.parse_args()
    rows = select(read_jsonl(a.train), a.source)
    root = a.root.resolve(strict=True)
    base = a.base.resolve(strict=True)
    path = a.out.resolve()
    path.mkdir(exist_ok=True, parents=True)
    if (path / "final").exists():
        raise FileExistsError("Choose a fresh run directory")
    write_jsonl(path / "train.jsonl", rows)
    draws = 0
    with (path / "draws.jsonl").open("w", encoding="utf8") as stream:
        for r in iter_plan(rows, 3, 260905, {"train", "dev"}):
            stream.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
            draws += 1
    cmd = command(a.model, a.source, root, base, path, draws)
    expected = recipe(a.model, a.source)["train_rows"]
    print(f"Generated {draws} training draws. The paper used {expected}.")
    print(shlex.join(cmd))
    if a.execute:
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
