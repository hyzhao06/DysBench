#!/usr/bin/env python3
"""Train Step-Audio-R1.1 with the shared final AudioBench LoRA recipe.

The released Step model exposes logits but no training loss or processor.  This
entry point therefore constructs the documented audio-token layout, supervises
only ``</think>{transcript}<|EOT|>``, and computes shifted causal-LM loss
explicitly.  The audio encoder and adapter remain frozen; LoRA is applied only
to the Qwen text transformer's attention and MLP projections.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
from pathlib import Path
import random
import sys
from typing import Any


PROMPTS = {
    "en": "Transcribe the speech exactly. Return only the transcription, with no explanation.",
    "zh": "请准确转写音频中的语音。只返回转写文本，不要解释。",
    "it": "Trascrivi esattamente il parlato. Restituisci solo la trascrizione, senza spiegazioni.",
    "de": "Transkribiere die Sprache genau. Gib nur die Transkription ohne Erklärung zurück.",
    "es": "Transcribe el habla exactamente. Devuelve solo la transcripción, sin explicaciones.",
}
LORA_TARGET_REGEX = (
    r"^model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(gate_proj|up_proj|down_proj))$"
)
EXPECTED_LORA_MODULES = 64 * 7
SAMPLE_RATE = 16000
AUDIO_PADDING_SAMPLES = 479
AUDIO_START_TOKEN_ID = 151688


def sparse_supervised_causal_loss(
    model: Any, inputs: dict[str, Any], labels: Any, torch: Any, F: Any
):
    """Compute the exact causal-LM loss without projecting ignored prompt tokens.

    The released Step wrapper always applies the 158,720-way LM head to every
    prompt and audio token.  Our labels mask all of those positions with -100,
    so their logits have exactly zero contribution to both the scalar loss and
    its gradients.  Running the frozen audio path and LoRA-injected Qwen body
    unchanged, then applying ``lm_head`` only to supervised shifted positions,
    is mathematically equivalent and substantially cheaper.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    input_ids = inputs["input_ids"]
    attention_mask = inputs.get("attention_mask")
    hidden_states = base.model.embed_tokens(input_ids).clone()
    wavs = inputs.get("wavs")
    wav_lens = inputs.get("wav_lens")
    if wavs is not None:
        if getattr(base, "bf16", False):
            wavs = wavs.bfloat16()
        encoded, feature_lengths = base.encoder(wavs, wav_lens)
        encoded = base.adapter(encoded)
        feature_lengths = (feature_lengths - 1) // 2 + 1
        insert_locations = torch.nonzero(input_ids == AUDIO_START_TOKEN_ID)
        insert_locations[:, 1] += 1
        if len(insert_locations) != len(feature_lengths):
            raise RuntimeError(
                "audio insertion count does not match encoded feature batch: "
                f"{len(insert_locations)} != {len(feature_lengths)}"
            )
        for index, location in enumerate(insert_locations):
            batch_index = int(location[0].item())
            start = int(location[1].item())
            length = int(feature_lengths[index].item())
            # With Accelerate model parallelism the speech adapter and token
            # embedding may live on different GPUs.  Preserve the autograd
            # edge while moving each encoded span to the embedding device
            # before inserting it into the decoder input.
            hidden_states[batch_index, start : start + length] = encoded[index, :length].to(
                device=hidden_states.device, dtype=hidden_states.dtype
            )

    transformer_hidden = base.model(
        inputs_embeds=hidden_states,
        attention_mask=attention_mask,
    )[0]
    shifted_hidden = transformer_hidden[..., :-1, :].contiguous()
    shifted_labels = labels[..., 1:].contiguous().to(transformer_hidden.device)
    supervised = shifted_labels.ne(-100)
    if not torch.any(supervised):
        raise RuntimeError("batch has no supervised target tokens")
    supervised_logits = base.lm_head(shifted_hidden[supervised]).float()
    loss = F.cross_entropy(supervised_logits, shifted_labels[supervised]).to(hidden_states.device)
    return loss, supervised_logits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--sampling-plan", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--per-device-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-source-seconds", type=float, default=30.0)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--seed", type=int, default=260905)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--logging-steps", type=int, default=25)
    parser.add_argument("--dataloader-num-workers", type=int, default=4)
    # The outer custom StepAudio2ForCausalLM wrapper does not advertise SDPA
    # dispatch support to Transformers, even though its inner Qwen blocks do.
    parser.add_argument(
        "--attn-implementation", default="eager", choices=["eager", "sdpa", "flash_attention_2"]
    )
    parser.add_argument("--device-map", choices=["auto"])
    parser.add_argument("--max-memory-mib-per-gpu", type=int)
    parser.add_argument(
        "--max-memory-json",
        help="Optional JSON object mapping visible GPU indices to MiB for nonuniform placement.",
    )
    parser.add_argument(
        "--dense-loss",
        action="store_true",
        help="Compatibility fallback that materializes logits for masked prompt positions.",
    )
    return parser.parse_args()


def feature_frame_count(waveform_samples: int) -> int:
    # torch.stft(center=True) produces 1 + floor(N / hop) frames after the
    # explicit right pad; the released helper drops its final frame.
    return (waveform_samples + AUDIO_PADDING_SAMPLES) // 160


def audio_token_count(feature_frames: int) -> int:
    usable = feature_frames - 2
    encoder_frames = (usable + 1) // 2 // 2
    return (encoder_frames - 1) // 2 + 1


def main() -> None:
    args = parse_args()
    if args.bf16 and args.fp16:
        raise SystemExit("choose only one of --bf16 and --fp16")
    if args.max_memory_mib_per_gpu and args.max_memory_json:
        raise SystemExit("choose only one max-memory option")
    positive = (
        args.epochs,
        args.per_device_batch_size,
        args.gradient_accumulation_steps,
        args.learning_rate,
        args.max_source_seconds,
        args.max_length,
        args.save_steps,
        args.logging_steps,
    )
    if any(value <= 0 for value in positive):
        raise SystemExit(
            "epoch, batch, optimizer, length, save and logging values must be positive"
        )

    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from manifest_utils import (
        apply_sampling_plan,
        file_sha256,
        read_jsonl,
        resolve_audio,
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
    sampling_plan = args.sampling_plan.resolve(strict=True) if args.sampling_plan else None
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.resume_from_checkpoint:
        raise FileExistsError(
            f"output is non-empty; use a fresh directory or --resume-from-checkpoint: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = apply_sampling_plan(read_jsonl(train_manifest), sampling_plan)
    trainer_epochs = 1.0 if sampling_plan else args.epochs
    if args.max_train_samples:
        rows = rows[: args.max_train_samples]
    if not rows:
        raise ValueError("training manifest is empty")
    if any(not row.get("is_disease") for row in rows):
        raise ValueError("training manifest contains a healthy row")

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), trust_remote_code=True, local_files_only=True, use_fast=True
    )
    tokenizer.padding_side = "right"
    token_ids = {
        name: tokenizer.convert_tokens_to_ids(token)
        for name, token in {
            "audio_start": "<audio_start>",
            "audio_end": "<audio_end>",
            "audio_patch": "<audio_patch>",
            "eot": "<|EOT|>",
        }.items()
    }
    if len(set(token_ids.values())) != len(token_ids) or any(
        value is None for value in token_ids.values()
    ):
        raise RuntimeError(f"Step special-token resolution failed: {token_ids}")
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        raise RuntimeError("Step tokenizer has no pad token")

    class AudioDataset(torch.utils.data.Dataset):
        def __init__(self, values: list[dict[str, Any]]):
            self.rows = values

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, Any]:
            row = self.rows[index]
            path = resolve_audio(package_root, row)
            waveform, sample_rate = sf.read(path, dtype="float32", always_2d=False)
            if waveform.ndim == 2:
                waveform = waveform.mean(axis=1)
            if waveform.ndim != 1:
                raise ValueError(f"unsupported audio shape for {path}: {waveform.shape}")
            if sample_rate != SAMPLE_RATE:
                raise ValueError(f"sample rate mismatch for {path}: {sample_rate} != {SAMPLE_RATE}")
            seconds = len(waveform) / SAMPLE_RATE
            if seconds > args.max_source_seconds:
                raise ValueError(
                    f"audio exceeds --max-source-seconds ({args.max_source_seconds:g}s): "
                    f"{row['sample_id']} has {seconds:.3f}s; no silent truncation"
                )
            feature_frames = feature_frame_count(len(waveform))
            # conv2 halves the time axis before the fixed 1500-position table.
            if (feature_frames + 1) // 2 > 1500:
                raise ValueError(
                    f"audio exceeds Step encoder context: {row['sample_id']} has "
                    f"{feature_frames} feature frames"
                )
            patch_count = audio_token_count(feature_frames)
            language = str(row.get("language", "en")).split("-", 1)[0].lower()
            task_prompt = PROMPTS.get(language, PROMPTS["en"])
            prefix = tokenizer.encode("<|BOT|>human\n", add_special_tokens=False)
            suffix = tokenizer.encode(
                task_prompt + "<|EOT|><|BOT|>assistant\n<think>\n",
                add_special_tokens=False,
            )
            target = tokenizer.encode(
                "</think>" + str(row["reference"]) + "<|EOT|>",
                add_special_tokens=False,
            )
            prompt_ids = (
                prefix
                + [token_ids["audio_start"]]
                + [token_ids["audio_patch"]] * patch_count
                + [token_ids["audio_end"]]
                + suffix
            )
            input_ids = prompt_ids + target
            if len(input_ids) > args.max_length:
                raise ValueError(
                    f"Step sequence exceeds --max-length={args.max_length}: "
                    f"{row['sample_id']} has {len(input_ids)} tokens"
                )
            return {
                "input_ids": input_ids,
                "labels": [-100] * len(prompt_ids) + target,
                "waveform": torch.from_numpy(np.asarray(waveform, dtype=np.float32)),
                "feature_frames": feature_frames,
                "sample_id": str(row["sample_id"]),
            }

    mel_filter = torch.from_numpy(
        librosa.filters.mel(sr=SAMPLE_RATE, n_fft=400, n_mels=128)
    ).float()
    hann_window = torch.hann_window(400)

    def log_mel(waveform: torch.Tensor) -> torch.Tensor:
        padded = F.pad(waveform.float(), (0, AUDIO_PADDING_SAMPLES))
        stft = torch.stft(padded, 400, 160, window=hann_window, return_complex=True)
        magnitudes = stft[..., :-1].abs().square()
        mel_spec = mel_filter @ magnitudes
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        return (log_spec + 4.0) / 4.0

    def collate(features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_tokens = max(len(item["input_ids"]) for item in features)
        input_ids = torch.full((len(features), max_tokens), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(features), max_tokens), dtype=torch.long)
        labels = torch.full((len(features), max_tokens), -100, dtype=torch.long)
        mels = [log_mel(item["waveform"]) for item in features]
        max_frames = max(mel.shape[-1] for mel in mels)
        wavs = torch.zeros((len(features), 128, max_frames), dtype=torch.float32)
        wav_lens = torch.empty(len(features), dtype=torch.long)
        for index, (item, mel) in enumerate(zip(features, mels)):
            length = len(item["input_ids"])
            input_ids[index, :length] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[index, :length] = 1
            labels[index, :length] = torch.tensor(item["labels"], dtype=torch.long)
            wavs[index, :, : mel.shape[-1]] = mel
            if mel.shape[-1] != item["feature_frames"]:
                raise RuntimeError(
                    f"feature-frame accounting mismatch for {item['sample_id']}: "
                    f"{mel.shape[-1]} != {item['feature_frames']}"
                )
            wav_lens[index] = mel.shape[-1] - 2
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "wavs": wavs,
            "wav_lens": wav_lens,
        }

    label_examples = []
    for row in smoke_subset(read_jsonl(train_manifest), 4):
        sample = AudioDataset([row])[0]
        target_ids = [token for token in sample["labels"] if token != -100]
        label_examples.append(
            {
                "sample_id": row["sample_id"],
                "language": row["language"],
                "sequence_tokens": len(sample["input_ids"]),
                "supervised_tokens": len(target_ids),
                "decoded_target": tokenizer.decode(target_ids, skip_special_tokens=False),
                "reference": row["reference"],
            }
        )
    (output_dir / "label_audit.json").write_text(
        json.dumps(label_examples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    dtype = torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else torch.float32
    model_kwargs: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": True,
        "dtype": dtype,
        "low_cpu_mem_usage": True,
        "attn_implementation": args.attn_implementation,
    }
    if args.device_map:
        gpu_count = torch.cuda.device_count()
        if gpu_count < 1:
            raise RuntimeError("--device-map requires at least one visible CUDA device")
        model_kwargs["device_map"] = args.device_map
        if args.max_memory_mib_per_gpu:
            model_kwargs["max_memory"] = {
                **{index: f"{args.max_memory_mib_per_gpu}MiB" for index in range(gpu_count)},
                "cpu": "0MiB",
            }
        elif args.max_memory_json:
            raw_memory = json.loads(args.max_memory_json)
            if not isinstance(raw_memory, dict) or not raw_memory:
                raise ValueError("--max-memory-json must be a non-empty JSON object")
            gpu_memory = {int(index): int(value) for index, value in raw_memory.items()}
            if any(index < 0 or index >= gpu_count for index in gpu_memory):
                raise ValueError(f"max-memory GPU index exceeds {gpu_count} visible devices")
            if set(gpu_memory) != set(range(gpu_count)) or any(
                value <= 0 for value in gpu_memory.values()
            ):
                raise ValueError("max-memory JSON must give positive MiB for every visible GPU")
            model_kwargs["max_memory"] = {
                **{index: f"{value}MiB" for index, value in gpu_memory.items()},
                "cpu": "0MiB",
            }
    model = AutoModelForCausalLM.from_pretrained(str(model_path), **model_kwargs)
    model.config.use_cache = False
    if hasattr(model, "model") and hasattr(model.model, "config"):
        model.model.config.use_cache = False
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=LORA_TARGET_REGEX,
    )
    model = get_peft_model(model, lora_config)
    matched = [name for name, module in model.named_modules() if name.endswith(".lora_A.default")]
    if len(matched) != EXPECTED_LORA_MODULES:
        raise RuntimeError(
            f"LoRA target audit failed: matched {len(matched)}, expected {EXPECTED_LORA_MODULES}"
        )
    unexpected_trainable = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and "lora_" not in name
    ]
    if unexpected_trainable:
        raise RuntimeError(f"non-LoRA parameters are trainable: {unexpected_trainable[:20]}")
    model.print_trainable_parameters()

    training_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": trainer_epochs,
        "per_device_train_batch_size": args.per_device_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": 0.03,
        "lr_scheduler_type": "linear",
        "max_grad_norm": 1.0,
        "optim": "adamw_torch",
        "logging_steps": args.logging_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 2,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "bf16": args.bf16,
        "fp16": args.fp16,
        "dataloader_num_workers": args.dataloader_num_workers,
        "dataloader_pin_memory": True,
        "remove_unused_columns": False,
        "report_to": [],
        "seed": args.seed,
        "data_seed": args.seed,
        "label_names": ["labels"],
        "max_steps": args.max_steps,
    }
    argument_names = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in argument_names:
        training_kwargs["eval_strategy"] = "no"
    elif "evaluation_strategy" in argument_names:
        training_kwargs["evaluation_strategy"] = "no"
    else:
        raise RuntimeError("installed Transformers has no evaluation-strategy argument")
    train_args = TrainingArguments(**training_kwargs)

    class PlannedTrainer(Trainer):
        model_accepts_loss_kwargs = False

        def _get_train_sampler(self, train_dataset=None):
            dataset = train_dataset if train_dataset is not None else self.train_dataset
            return torch.utils.data.SequentialSampler(dataset)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            if args.dense_loss:
                model_outputs = model(**inputs)
                logits = model_outputs.logits
                shifted_logits = logits[..., :-1, :].contiguous().float()
                shifted_labels = labels[..., 1:].contiguous().to(logits.device)
                loss = F.cross_entropy(
                    shifted_logits.view(-1, shifted_logits.size(-1)),
                    shifted_labels.view(-1),
                    ignore_index=-100,
                )
                outputs = model_outputs if return_outputs else None
            else:
                loss, supervised_logits = sparse_supervised_causal_loss(
                    model,
                    inputs,
                    labels,
                    torch,
                    F,
                )
                outputs = {"logits": supervised_logits} if return_outputs else None
            return (loss, outputs) if return_outputs else loss

    class GradientAudit(TrainerCallback):
        def on_pre_optimizer_step(self, args_, state, control, model=None, **kwargs):
            if state.global_step != 0 or (output_dir / "gradient_audit.json").exists():
                return
            gradients = [
                (name, parameter.grad)
                for name, parameter in model.named_parameters()
                if parameter.requires_grad
            ]
            if any(
                gradient is not None and not torch.isfinite(gradient).all()
                for _, gradient in gradients
            ):
                raise RuntimeError("non-finite LoRA gradient")
            nonzero = [
                name
                for name, gradient in gradients
                if gradient is not None and torch.count_nonzero(gradient).item()
            ]
            if not nonzero:
                raise RuntimeError("no nonzero LoRA gradients on first optimizer step")
            (output_dir / "gradient_audit.json").write_text(
                json.dumps({"status": "ok", "nonzero_modules": nonzero}, indent=2) + "\n",
                encoding="utf-8",
            )

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": train_args,
        "train_dataset": AudioDataset(rows),
        "data_collator": collate,
        "callbacks": [GradientAudit()],
    }
    trainer_parameters = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_parameters:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_parameters:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = PlannedTrainer(**trainer_kwargs)

    expected_steps = math.ceil(
        len(rows) / (args.per_device_batch_size * args.gradient_accumulation_steps)
    )
    run_config = vars(args).copy()
    run_config.update(
        {
            "schema_version": "audiobench.step_audio_lora_run.v1",
            "model_path": str(model_path),
            "train_manifest": str(train_manifest),
            "sampling_plan": str(sampling_plan) if sampling_plan else None,
            "train_rows": len(rows),
            "trainer_epochs": trainer_epochs,
            "sampling_plan_is_preexpanded": bool(sampling_plan),
            "package_root": str(package_root),
            "input_sha256": {
                str(path): file_sha256(path)
                for path in (train_manifest, sampling_plan)
                if path is not None
            },
            "effective_batch_size_if_single_gpu": (
                args.per_device_batch_size * args.gradient_accumulation_steps
            ),
            "expected_global_steps_if_full_run": expected_steps,
            "draw_order": "sequential; plan is pre-randomized",
            "selection_metric": None,
            "supervision": "assistant target only: </think>{reference}<|EOT|>",
            "loss_projection": (
                "dense compatibility path"
                if args.dense_loss
                else "exact sparse supervised LM-head projection; ignored prompt/audio positions are not materialized"
            ),
            "lora_target_regex": LORA_TARGET_REGEX,
            "matched_lora_module_count": len(matched),
            "matched_lora_module_examples": matched[:20],
            "frozen_components": ["audio_encoder", "audio_adapter", "token_embeddings", "lm_head"],
            "wrapper_command": [sys.executable, *sys.argv],
        }
    )
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(output_dir / "adapter"))
    tokenizer.save_pretrained(str(output_dir / "adapter"))
    trainer.save_state()
    (output_dir / "training_complete.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "global_step": trainer.state.global_step,
                "expected_global_steps_if_full_run": expected_steps,
                "adapter": "adapter",
                "partial_run": bool(args.max_train_samples or args.max_steps > 0),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
