#!/usr/bin/env python3
"""Train the agreed Whisper LoRA recipe from a common AudioBench manifest.

This launcher intentionally does not perform any implicit split, sampling, or
audio truncation.  A draw plan made by ``make_sampling_plan.py`` can be passed
to reproduce the exact order used by the Qwen launcher.

监督目标是按语言转写音频；只训练 q_proj/v_proj 的 LoRA，基座冻结。
默认 rank=16、alpha=32、dropout=.05、LR=1e-4、micro batch=1、梯度累积=32。
有 dev 时按最低 loss 选 checkpoint；final 无 dev，保存固定训练末尾 adapter。
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import random
import sys
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sampling-plan", type=Path)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-source-seconds", type=float, default=30.0)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-dev-samples", type=int)
    parser.add_argument("--seed", type=int, default=260905)
    parser.add_argument(
        "--bf16", action="store_true", help="use BF16 (recommended on Ampere or newer)"
    )
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=-1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.bf16 and args.fp16:
        raise SystemExit("choose only one of --bf16 and --fp16")
    if args.epochs <= 0 or args.per_device_batch_size <= 0 or args.gradient_accumulation_steps <= 0:
        raise SystemExit("epochs, batch size, and accumulation steps must be positive")
    if args.eval_steps <= 0:
        raise SystemExit("--eval-steps must be positive")
    if args.max_source_seconds <= 0:
        raise SystemExit("--max-source-seconds must be positive")

    # Heavy imports stay below argument validation so ``--help`` works in a
    # clean packaging environment.
    import numpy as np
    import soundfile as sf
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
        TrainerCallback,
    )

    from manifest_utils import (
        apply_sampling_plan,
        read_jsonl,
        resolve_audio,
        file_sha256,
        smoke_subset,
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    package_root = args.package_root.resolve(strict=True)
    model_path = args.model_path.resolve(strict=True)
    train_manifest = args.train_manifest.resolve(strict=True)
    dev_manifest = args.dev_manifest.resolve(strict=True) if args.dev_manifest else None
    output_dir = args.output_dir.resolve()
    process_rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if (
        process_rank == 0
        and output_dir.exists()
        and any(output_dir.iterdir())
        and not args.resume_from_checkpoint
    ):
        raise FileExistsError(
            f"output is non-empty; use a new directory or --resume-from-checkpoint: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    train_rows = apply_sampling_plan(
        read_jsonl(train_manifest), args.sampling_plan.resolve() if args.sampling_plan else None
    )
    trainer_epochs = 1.0 if args.sampling_plan else args.epochs
    # sampling_plan 已展开三轮抽样，不能再乘框架 epochs 或额外打乱。
    dev_rows = read_jsonl(dev_manifest) if dev_manifest else []
    if args.max_train_samples:
        train_rows = train_rows[: args.max_train_samples]
    if args.max_dev_samples and dev_rows:
        dev_rows = smoke_subset(dev_rows, args.max_dev_samples)
    for name, rows in (("train", train_rows), ("dev", dev_rows)):
        if not rows:
            if name == "dev" and dev_manifest is None:
                continue
            raise ValueError(f"{name} manifest is empty")
        if any(not row.get("is_disease") for row in rows):
            raise ValueError(f"{name} manifest contains a healthy row")

    processor = WhisperProcessor.from_pretrained(str(model_path), local_files_only=True)
    sampling_rate = int(processor.feature_extractor.sampling_rate)
    max_samples = int(args.max_source_seconds * sampling_rate)

    class AudioDataset(torch.utils.data.Dataset):
        def __init__(self, rows: list[dict]):
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, Any]:
            row = self.rows[index]
            audio_path = resolve_audio(package_root, row)
            audio, sr = sf.read(audio_path, dtype="float32", always_2d=False)
            if audio.ndim != 1:
                audio = audio.mean(axis=1)
            if sr != sampling_rate:
                raise ValueError(f"sample rate mismatch for {audio_path}: {sr} != {sampling_rate}")
            if len(audio) > max_samples:
                raise ValueError(
                    f"audio exceeds --max-source-seconds ({args.max_source_seconds:g}s): "
                    f"{row['sample_id']} has {len(audio) / sampling_rate:.2f}s; no silent truncation"
                )
            features = processor.feature_extractor(
                audio, sampling_rate=sampling_rate
            ).input_features[0]
            # Whisper labels need the language/task prefix.  The dataset is
            # single-worker by design, so this tokenizer state is deterministic.
            processor.tokenizer.set_prefix_tokens(
                language=str(row["language"]), task="transcribe", predict_timestamps=False
            )
            labels = processor.tokenizer(str(row["reference"])).input_ids
            if len(labels) - 1 > 448:
                raise ValueError(f"Whisper target exceeds 448 tokens: {row['sample_id']}")
            return {"input_features": features, "labels": labels, "sample_id": row["sample_id"]}

    def collate(features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = torch.tensor(
            np.stack([item["input_features"] for item in features]), dtype=torch.float32
        )
        label_batch = processor.tokenizer.pad(
            [{"input_ids": item["labels"]} for item in features], padding=True, return_tensors="pt"
        )
        labels = label_batch["input_ids"].masked_fill(label_batch["attention_mask"].ne(1), -100)
        # Whisper's shift_tokens_right inserts this token during forward.
        if (labels[:, 0] == model.config.decoder_start_token_id).all():
            labels = labels[:, 1:]
        return {"input_features": input_features, "labels": labels}

    model_dtype = torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else torch.float32
    model = WhisperForConditionalGeneration.from_pretrained(
        str(model_path), local_files_only=True, torch_dtype=model_dtype
    )
    model.config.use_cache = False
    model.generation_config.use_cache = False
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        # Generic PeftModel preserves Whisper's input_features API. The text
        # SEQ_2_SEQ_LM wrapper forwards unsupported input_ids/inputs_embeds.
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    matched = [name for name, _ in model.named_modules() if name.endswith(("q_proj", "v_proj"))]
    if not matched:
        raise RuntimeError(
            "LoRA target modules q_proj/v_proj did not match this Whisper checkpoint"
        )

    training_kwargs = dict(
        output_dir=str(output_dir),
        num_train_epochs=trainer_epochs,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=0.03,
        max_grad_norm=1.0,
        optim="adamw_torch",
        logging_steps=25,
        eval_steps=args.eval_steps,
        # The sampling plan already expands all three draws into one trainer
        # epoch.  Saving only at epoch end therefore leaves long final runs
        # without a resumable checkpoint for many hours.
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        predict_with_generate=False,
        prediction_loss_only=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=args.bf16,
        fp16=args.fp16,
        dataloader_num_workers=args.dataloader_num_workers,
        remove_unused_columns=False,
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
        label_names=["labels"],
        max_steps=args.max_steps,
        ddp_find_unused_parameters=False,
    )
    # Transformers renamed evaluation_strategy to eval_strategy across nearby
    # releases.  Select the spelling exposed by the installed version rather
    # than silently failing after a long environment setup.
    argument_names = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    eval_value = "steps" if dev_rows else "no"
    if "eval_strategy" in argument_names:
        training_kwargs["eval_strategy"] = eval_value
    elif "evaluation_strategy" in argument_names:
        training_kwargs["evaluation_strategy"] = eval_value
    else:
        raise RuntimeError(
            "installed Transformers has neither eval_strategy nor evaluation_strategy"
        )
    if dev_rows:
        training_kwargs.update(
            {
                "load_best_model_at_end": True,
                "metric_for_best_model": "eval_loss",
                "greater_is_better": False,
            }
        )
    train_args = Seq2SeqTrainingArguments(**training_kwargs)

    class PlannedTrainer(Seq2SeqTrainer):
        def _get_train_sampler(self, train_dataset=None):
            dataset = train_dataset if train_dataset is not None else self.train_dataset
            # Return one global sequential sampler. Trainer/Accelerate shards
            # its batch sampler exactly once after dataloader construction;
            # pre-sharding here would halve the draw plan a second time.
            return torch.utils.data.SequentialSampler(dataset)

    class GradientAudit(TrainerCallback):
        def on_pre_optimizer_step(self, args_, state, control, model=None, **kwargs):
            if state.global_step != 0 or not state.is_world_process_zero:
                return
            grads = [(name, p.grad) for name, p in model.named_parameters() if p.requires_grad]
            if any(g is not None and not torch.isfinite(g).all() for _, g in grads):
                raise RuntimeError("non-finite LoRA gradient")
            nonzero = [name for name, g in grads if g is not None and torch.count_nonzero(g).item()]
            if not nonzero:
                raise RuntimeError("no nonzero LoRA gradients on first optimizer step")
            (output_dir / "gradient_audit.json").write_text(
                json.dumps({"status": "ok", "nonzero_modules": nonzero}, indent=2) + "\n"
            )

    trainer_kwargs = dict(
        model=model,
        args=train_args,
        train_dataset=AudioDataset(train_rows),
        eval_dataset=AudioDataset(dev_rows) if dev_rows else None,
        data_collator=collate,
        callbacks=[GradientAudit()],
    )
    trainer_parameters = inspect.signature(Seq2SeqTrainer.__init__).parameters
    if "processing_class" in trainer_parameters:
        trainer_kwargs["processing_class"] = processor
    elif "tokenizer" in trainer_parameters:
        trainer_kwargs["tokenizer"] = processor
    trainer = PlannedTrainer(**trainer_kwargs)
    label_examples = []
    for row in smoke_subset(read_jsonl(train_manifest), 4):
        sample = AudioDataset([row])[0]
        label_examples.append(
            {
                "sample_id": row["sample_id"],
                "language": row["language"],
                "supervised_tokens": len(sample["labels"]) - 1,
                "decoded_labels": processor.tokenizer.decode(
                    sample["labels"], skip_special_tokens=True
                ),
                "reference": row["reference"],
            }
        )
    if process_rank == 0:
        (output_dir / "label_audit.json").write_text(
            json.dumps(label_examples, ensure_ascii=False, indent=2) + "\n"
        )
    run_config = vars(args).copy()
    run_config.update(
        {
            "model_path": str(model_path),
            "train_manifest": str(train_manifest),
            "dev_manifest": str(dev_manifest),
            "train_rows": len(train_rows),
            "dev_rows": len(dev_rows),
            "matched_lora_module_count": len(matched),
            "matched_lora_module_examples": matched[:20],
            "sampling_rate": sampling_rate,
            "distributed_world_size": world_size,
            "effective_batch_size": args.per_device_batch_size
            * args.gradient_accumulation_steps
            * world_size,
            "trainer_epochs": trainer_epochs,
            "sampling_plan_is_preexpanded": bool(args.sampling_plan),
            "package_root": str(package_root),
            "input_sha256": {
                str(p): file_sha256(p)
                for p in [train_manifest, dev_manifest, args.sampling_plan]
                if p
            },
            "selection_metric": "eval_loss" if dev_rows else None,
            "draw_order": "sequential; plan is pre-randomized",
            "wrapper_command": [sys.executable, *sys.argv],
        }
    )
    if process_rank == 0:
        (output_dir / "run_config.json").write_text(
            json.dumps(run_config, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(output_dir / "adapter"))
    if process_rank == 0:
        processor.save_pretrained(str(output_dir / "adapter"))
    trainer.save_state()
    trainer.accelerator.wait_for_everyone()
    if process_rank == 0:
        (output_dir / "training_complete.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "global_step": trainer.state.global_step,
                    "best_model_checkpoint": trainer.state.best_model_checkpoint,
                    "best_metric": trainer.state.best_metric,
                    "adapter": "adapter",
                    "partial_run": bool(args.max_train_samples or args.max_steps > 0),
                },
                indent=2,
            )
            + "\n"
        )
    print(
        json.dumps(
            {"output_dir": str(output_dir), "adapter": str(output_dir / "adapter")},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
