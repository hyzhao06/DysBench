#!/usr/bin/env python3
"""Prepare and launch a Qwen Omni Thinker-only LoRA job.

The launcher converts the model-neutral manifest to the native ms-swift audio
SFT JSONL format and consumes the same precomputed draw plan as Whisper.  It
is a dry run unless ``--execute`` is supplied.  A small help-probe selects the
new ``--tuner_type`` spelling or the legacy ``--train_type`` spelling; the two
are never mixed silently.
"""

# Restrict LoRA to the Thinker language model and supervise only the
# assistant transcript. Keep audio and vision encoders frozen and use the
# complete sampling plan once, without an additional validation split.

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable

PROMPTS = {
    "en": "Transcribe the speech exactly. Return only the transcription, with no explanation.",
    "zh": "请准确转写音频中的语音。只返回转写文本，不要解释。",
    "it": "Trascrivi esattamente il parlato. Restituisci solo la trascrizione, senza spiegazioni.",
    "de": "Transkribiere die Sprache genau. Gib nur die Transkription ohne Erklärung zurück.",
    "es": "Transcribe el habla exactamente. Devuelve solo la transcripción, sin explicaciones.",
}

MODEL_RECIPES = {
    "qwen2_5_omni": {
        "schema_version": "dysbench.qwen25_lora_run.v1",
        "target_regex": (
            r"^thinker\.model\.layers\.\d+\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
            r"mlp\.(gate_proj|up_proj|down_proj))$"
        ),
    },
    # Qwen3-Omni replaces each dense MLP with 128 routed experts.  Applying
    # rank-16 LoRA to every expert projection is the direct architectural
    # analogue of the frozen Qwen2.5 recipe; the router itself stays frozen.
    "qwen3_omni": {
        "schema_version": "dysbench.qwen3_lora_run.v1",
        "target_regex": (
            r"^thinker\.model\.layers\.\d+\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
            r"mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj))$"
        ),
    },
}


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


def apply_plan(rows: list[dict], plan: Path | None) -> list[dict]:
    if plan is None:
        return rows
    by_id = {str(row["sample_id"]): row for row in rows}
    out: list[dict] = []
    for item in read_jsonl(plan):
        sample_id = str(item.get("sample_id", ""))
        if sample_id not in by_id:
            raise KeyError(f"sampling plan references missing sample_id: {sample_id}")
        out.append(by_id[sample_id])
    if not out:
        raise ValueError(f"sampling plan is empty: {plan}")
    return out


def make_view(rows: Iterable[dict], package_root: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            if not row.get("is_disease"):
                raise ValueError(f"healthy row in Qwen training view: {row.get('sample_id')}")
            audio = Path(str(row["audio"]))
            audio_path = audio if audio.is_absolute() else package_root / audio
            audio_path = audio_path.resolve(strict=True)
            language = str(row.get("language", "en")).split("-", 1)[0].lower()
            prompt = PROMPTS.get(language, PROMPTS["en"])
            item = {
                "id": row["sample_id"],
                "messages": [
                    {
                        "role": "user",
                        "content": f"<audio>{prompt}",
                    },
                    {
                        "role": "assistant",
                        "content": str(row["reference"]),
                    },
                ],
                "audios": [str(audio_path)],
                "metadata": {
                    "sample_id": row["sample_id"],
                    "dataset": row["dataset"],
                    "speaker_id": row["speaker_id"],
                },
            }
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, default=Path.cwd())
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sampling-plan", type=Path)
    parser.add_argument("--swift-executable", default="swift")
    parser.add_argument(
        "--model-type",
        choices=tuple(MODEL_RECIPES),
        default="qwen2_5_omni",
        help="ms-swift model family; defaults preserve the frozen Qwen2.5 run",
    )
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-dev-samples", type=int)
    parser.add_argument("--seed", type=int, default=260905)
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument(
        "--expected-full-steps",
        type=int,
        help="expected terminal optimizer step for a complete fixed-plan run",
    )
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="actually start swift; default only prepares and prints",
    )
    parser.add_argument(
        "--legacy-train-type", action="store_true", help="force old --train_type spelling"
    )
    parser.add_argument(
        "--gradient-checkpointing-reentrant",
        action="store_true",
        help="use reentrant checkpointing for models with dynamic MoE routing",
    )
    parser.add_argument(
        "--extra-swift-arg", action="append", default=[], help="append one raw argument; repeatable"
    )
    return parser.parse_args()


def option_supported(help_text: str, name: str) -> bool:
    return f"--{name}" in help_text


def build_command(
    args: argparse.Namespace, train_view: Path, dev_view: Path | None, help_text: str
) -> tuple[list[str], list[str]]:
    exe = args.swift_executable
    command = [exe, "sft", "--model", str(args.model_path.resolve()), "--dataset", str(train_view)]
    if dev_view is not None:
        command += ["--val_dataset", str(dev_view)]
    skipped: list[str] = []
    if args.legacy_train_type:
        command += ["--train_type", "lora"]
    elif option_supported(help_text, "tuner_type") or not help_text:
        command += ["--tuner_type", "lora"]
    elif option_supported(help_text, "train_type"):
        command += ["--train_type", "lora"]
    else:
        raise RuntimeError(
            "swift sft exposes neither --tuner_type nor --train_type; inspect the installed ms-swift version"
        )

    recipe = MODEL_RECIPES[args.model_type]
    values = {
        "lora_rank": str(args.lora_rank),
        "lora_alpha": str(args.lora_alpha),
        "lora_dropout": str(args.lora_dropout),
        "target_regex": recipe["target_regex"],
        "freeze_llm": "false",
        "freeze_vit": "true",
        "freeze_aligner": "true",
        "gradient_checkpointing": "true",
        "per_device_train_batch_size": str(args.per_device_batch_size),
        "per_device_eval_batch_size": str(args.per_device_batch_size),
        "gradient_accumulation_steps": str(args.gradient_accumulation_steps),
        "learning_rate": str(args.learning_rate),
        "weight_decay": str(args.weight_decay),
        "num_train_epochs": str(1.0 if args.sampling_plan else args.epochs),
        "eval_strategy": "steps" if dev_view is not None else "no",
        "eval_steps": str(args.eval_steps),
        # Final jobs have no development set, but they can run for many hours.
        # Periodic checkpoints make those runs restart-safe without changing
        # the optimization recipe or using checkpoint scores for selection.
        "save_strategy": "steps",
        "save_steps": str(args.save_steps),
        "save_total_limit": "2",
        "max_length": str(args.max_length),
        "bf16": "true",
        "max_grad_norm": "1.0",
        "dataloader_num_workers": "0",
        "dataset_num_proc": "1",
        "split_dataset_ratio": "0",
        "dataset_shuffle": "false",
        "train_dataloader_shuffle": "false",
        "val_dataset_shuffle": "false",
        "strict": "true",
        "remove_unused_columns": "true",
        "truncation_strategy": "delete",  # template raises; strict=True prevents dropping/replacing the row
        "model_type": args.model_type,
        "torch_dtype": "bfloat16",
        "attn_impl": "sdpa",
        "device_map": "auto",
        "model_kwargs": '{"enable_audio_output": false}',
        "system": "You are a helpful assistant.",
        "external_plugins": str(Path(__file__).with_name("audit_plugin.py").resolve()),
        "gradient_checkpointing_kwargs": (
            '{"use_reentrant": true}'
            if args.gradient_checkpointing_reentrant
            else '{"use_reentrant": false}'
        ),
        "warmup_ratio": "0.03",
        "lr_scheduler_type": "linear",
        "logging_steps": "1" if args.max_train_samples else "25",
        "report_to": "none",
        "add_version": "false",
        "max_steps": str(args.max_steps),
        "data_seed": str(args.seed),
        "seed": str(args.seed),
        "output_dir": str(args.output_dir.resolve()),
    }
    if dev_view is not None:
        values.update(
            {
                "load_best_model_at_end": "true",
                "metric_for_best_model": "eval_loss",
                "greater_is_better": "false",
            }
        )
    # Optional switches are included only when the installed CLI advertises
    # them.  This makes the wrapper fail loudly for required data/model flags
    # while avoiding accidental version mixing for model-specific switches.
    # Recipe and data-integrity options must never be silently skipped.
    required = set(values)
    if (
        help_text
        and not option_supported(help_text, "eval_strategy")
        and option_supported(help_text, "evaluation_strategy")
    ):
        values["evaluation_strategy"] = values.pop("eval_strategy")
    for name, value in values.items():
        if not help_text or option_supported(help_text, name):
            command += [f"--{name}", value]
        elif name in required:
            raise RuntimeError(f"installed swift sft does not expose required option --{name}")
        else:
            skipped.append(name)
    command += list(args.extra_swift_arg)
    if args.resume_from_checkpoint:
        command += ["--resume_from_checkpoint", str(args.resume_from_checkpoint.resolve())]
    return command, skipped


def main() -> None:
    args = parse_args()
    if (
        args.epochs <= 0
        or args.per_device_batch_size <= 0
        or args.gradient_accumulation_steps <= 0
        or args.save_steps <= 0
    ):
        raise SystemExit("epochs, batch size, accumulation steps, and save steps must be positive")
    if args.expected_full_steps is not None:
        if args.expected_full_steps <= 0:
            raise SystemExit("expected full steps must be positive")
        if args.max_steps > 0 and args.max_steps != args.expected_full_steps:
            raise SystemExit("explicit max steps must equal expected full steps for a complete run")
    package_root = args.package_root.resolve(strict=True)
    model_path = args.model_path.resolve(strict=True)
    if not model_path.is_dir():
        raise FileNotFoundError(model_path)
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.resume_from_checkpoint:
        raise FileExistsError(f"output is non-empty: {output_dir}; use a fresh directory or resume")
    output_dir.mkdir(parents=True, exist_ok=True)
    train_rows = apply_plan(
        read_jsonl(args.train_manifest.resolve(strict=True)),
        args.sampling_plan.resolve() if args.sampling_plan else None,
    )
    trainer_epochs = 1.0 if args.sampling_plan else args.epochs
    dev_rows = read_jsonl(args.dev_manifest.resolve(strict=True)) if args.dev_manifest else []
    if args.max_train_samples:
        train_rows = train_rows[: args.max_train_samples]
    if args.dev_manifest and not dev_rows:
        raise ValueError("dev manifest is empty")
    if args.max_dev_samples:
        from dysbench.models.common.manifest_utils import smoke_subset

        dev_rows = smoke_subset(dev_rows, args.max_dev_samples)
    if not train_rows:
        raise ValueError("train view must be non-empty")
    train_view = output_dir / "dataset_view" / "train.jsonl"
    dev_view = output_dir / "dataset_view" / "dev.jsonl" if dev_rows else None
    make_view(train_rows, package_root, train_view)
    if dev_view is not None:
        make_view(dev_rows, package_root, dev_view)

    help_text = ""
    swift_path = shutil.which(args.swift_executable)
    if swift_path:
        # swift 3.10's preliminary unsloth parser intercepts --help and only
        # prints --tuner_backend. Introspect the actual dataclass instead.
        probe_env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                "from dataclasses import fields; from swift.llm import TrainArguments; print('\\n'.join('--'+f.name for f in fields(TrainArguments)))",
            ],
            text=True,
            capture_output=True,
            check=False,
            env=probe_env,
        )
        if probe.returncode:
            raise RuntimeError(f"swift TrainArguments inspection failed:\n{probe.stderr[-4000:]}")
        help_text = (probe.stdout or "") + "\n" + (probe.stderr or "")
    elif args.execute:
        raise FileNotFoundError(
            f"cannot find {args.swift_executable!r}; install and pin ms-swift before --execute"
        )

    command, skipped = build_command(args, train_view, dev_view, help_text)
    run_config = {
        "schema_version": MODEL_RECIPES[args.model_type]["schema_version"],
        "model_type": args.model_type,
        "target_regex": MODEL_RECIPES[args.model_type]["target_regex"],
        "model_path": str(model_path),
        "train_manifest": str(args.train_manifest.resolve()),
        "dev_manifest": str(args.dev_manifest.resolve()) if args.dev_manifest else None,
        "sampling_plan": str(args.sampling_plan.resolve()) if args.sampling_plan else None,
        "train_rows": len(train_rows),
        "dev_rows": len(dev_rows),
        "trainer_epochs": trainer_epochs,
        "expected_full_steps": args.expected_full_steps,
        "sampling_plan_is_preexpanded": bool(args.sampling_plan),
        "command": command,
        "wrapper_command": [sys.executable, *sys.argv],
        "command_shell": shlex.join(command),
        "skipped_unadvertised_options": skipped,
        "package_root": str(package_root),
    }
    from dysbench.models.common.manifest_utils import file_sha256

    run_config["input_sha256"] = {
        str(p.resolve()): file_sha256(p)
        for p in [args.train_manifest, args.dev_manifest, args.sampling_plan]
        if p
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(shlex.join(command))
    if not args.execute:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "train_view": str(train_view),
                    "dev_view": str(dev_view) if dev_view else None,
                    "skipped": skipped,
                },
                ensure_ascii=False,
            )
        )
        return
    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env["ENABLE_AUDIO_OUTPUT"] = "false"
    subprocess.run(command, check=True, env=env)
    states = sorted(
        output_dir.glob("checkpoint-*/trainer_state.json"),
        key=lambda p: int(p.parent.name.split("-")[-1]),
    )
    if not states:
        raise RuntimeError("swift completed without a saved trainer state")
    state = json.loads(states[-1].read_text())
    selected = (
        Path(state["best_model_checkpoint"])
        if dev_rows and state.get("best_model_checkpoint")
        else states[-1].parent
    )
    if dev_rows and not state.get("best_model_checkpoint"):
        raise RuntimeError("no dev evaluation checkpoint; lower --eval-steps for short runs")
    adapter = output_dir / "adapter"
    adapter.mkdir(exist_ok=True)
    for path in selected.iterdir():
        if (
            path.is_file()
            and (
                path.name.startswith("adapter_")
                or path.suffix in {".json", ".txt", ".model", ".jinja"}
            )
            and path.name != "trainer_state.json"
        ):
            shutil.copy2(path, adapter / path.name)
    global_step = int(state["global_step"])
    if args.expected_full_steps is not None and global_step != args.expected_full_steps:
        raise RuntimeError(
            f"terminal global step mismatch: {global_step} != {args.expected_full_steps}"
        )
    explicit_partial = args.max_steps > 0 and (
        args.expected_full_steps is None or args.max_steps != args.expected_full_steps
    )
    (output_dir / "training_complete.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "global_step": global_step,
                "best_model_checkpoint": state.get("best_model_checkpoint"),
                "best_metric": state.get("best_metric"),
                "adapter": "adapter",
                "partial_run": bool(args.max_train_samples or explicit_partial),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
