"""Dispatch one base or LoRA run. Inputs are paths to local assets."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
MODELS = json.loads((HERE / "configs/models.json").read_text())
LANGUAGES = {
    "torgo": "en",
    "uaspeech": "en",
    "cdsd": "zh",
    "easycall": "it",
    "germanpd": "de",
    "pc_gita": "es",
}


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for b in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def check_manifest(path, root):
    ids = set()
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            key = r["sample_id"]
            if not key or key in ids or not r["speaker_id"] or not r["clinical_group"]:
                raise ValueError("Missing identity fields or duplicate sample ID")
            if LANGUAGES[r["dataset"]] != r["language"]:
                raise ValueError("Language cue does not match test corpus")
            if not isinstance(r["reference"], str) or not r["reference"].strip():
                raise ValueError("Missing reference")
            audio = (root / r["audio"]).resolve(strict=True)
            if not audio.is_relative_to(root / "data") or not audio.is_file():
                raise ValueError("Audio must be a file inside ROOT/data")
            ids.add(key)
    if not ids:
        raise ValueError("Empty manifest")
    return ids


def run(*args):
    subprocess.run([sys.executable, "-m", *map(str, args)], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--gpu-mib", type=int, help="Qwen3 and Step-Audio multi-GPU memory limit per visible GPU"
    )
    p.add_argument(
        "--check", action="store_true", help="Validate inputs without loading model weights"
    )
    a = p.parse_args()
    m = a.model
    if a.gpu_mib is not None and (m not in ("step_audio", "qwen3") or a.gpu_mib <= 0):
        p.error("--gpu-mib requires a positive value for Qwen3 or Step-Audio")
    root = a.root.resolve(strict=True)
    base = a.base.resolve(strict=True)
    manifest = a.manifest.resolve(strict=True)
    out = a.out.resolve()
    ids = check_manifest(manifest, root)
    if not (base / "config.json").is_file():
        p.error("Missing base config")
    info = dict(
        model=m,
        base=str(base),
        root=str(root),
        manifest=digest(manifest),
        rows=len(ids),
        adapter=None,
    )
    common = ["--manifest", manifest]
    if a.adapter:
        d = a.adapter.resolve(strict=True)
        cfg = json.loads((d / "adapter_config.json").read_text())
        if (
            cfg["base_model_name_or_path"] in [s["repo"] for s in MODELS.values()]
            and cfg["base_model_name_or_path"] != MODELS[m]["repo"]
        ):
            p.error("Adapter belongs to another model")
        info["adapter"] = [
            digest(d / "adapter_config.json"),
            digest(d / "adapter_model.safetensors"),
        ]
        common += ["--adapter", d]
    if a.check:
        print(json.dumps(info, indent=2))
        return
    out.mkdir(parents=True, exist_ok=True)
    config = out / "run.json"
    if config.exists():
        if json.loads(config.read_text()) != info:
            raise ValueError("Run inputs changed. Choose a new output directory.")
    elif any(out.iterdir()):
        raise FileExistsError("Use an empty directory for a new run")
    else:
        config.write_text(json.dumps(info, indent=2) + "\n")
    pred = out / "predictions.jsonl"
    if m in ("whisper", "qwen25"):
        run(
            "dysbench.models.common.infer",
            "--model",
            m,
            "--base",
            base,
            "--project-root",
            root,
            "--output",
            pred,
            "--batch-size",
            8 if m == "whisper" else 1,
            *common,
        )
    elif m == "phi4":
        run(
            "dysbench.models.phi4.infer",
            "--root",
            root,
            "--base",
            base,
            "--output",
            out,
            "--shard",
            0,
            "--shards",
            1,
            "--batch-size",
            1,
            *common,
        )
        pred = out / "shard-0.jsonl"
    else:
        if m == "qwen3":
            plan = out / "plan.jsonl"
            if not plan.exists():
                run(
                    "dysbench.models.qwen.plan_qwen3",
                    "--project-root",
                    root,
                    "--manifest",
                    manifest,
                    "--output",
                    plan,
                    "--receipt",
                    out / "plan.json",
                    "--expected-rows",
                    len(ids),
                )
            common += ["--batch-plan", plan, "--batch-size", 8]
        else:
            common += ["--allow-missing-final-as-empty", "--batch-size", 16]
        if a.gpu_mib:
            common += ["--device-map", "auto", "--max-memory-per-gpu-mib", a.gpu_mib]
        run(
            "dysbench.models.qwen.infer_qwen3"
            if m == "qwen3"
            else "dysbench.models.step_audio.infer",
            "--project-root",
            root,
            "--model",
            base,
            "--output-root",
            out,
            "--cohort",
            "evaluation",
            "--worker-index",
            0,
            "--worker-count",
            1,
            "--max-new-tokens",
            MODELS[m]["new_tokens"],
            *common,
        )
        pred = out / "transcripts/workers/worker-000-of-001/predictions.jsonl"
    seen = set()
    with pred.open() as stream:
        for row in map(json.loads, stream):
            key = row["sample_id"]
            if (
                key in seen
                or row["status"] not in ("ok", "success")
                or (m == "step_audio" and not row.get("audio_encoder_forwarded"))
            ):
                raise RuntimeError(f"Invalid or duplicate prediction for {key}")
            seen.add(key)
    if seen != ids:
        raise RuntimeError("Incomplete coverage")
    if pred != out / "predictions.jsonl":
        import shutil

        shutil.copyfile(pred, out / "predictions.jsonl")
    print(f"Completed {len(ids)} samples in {out}")


if __name__ == "__main__":
    main()
