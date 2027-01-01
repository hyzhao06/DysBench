"""Train one frozen speaker fold or final plan; no implicit resampling or early stop."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import soundfile as sf
import torch
from transformers import Trainer, TrainingArguments, TrainerCallback, set_seed
from phi4_model import load_model, load_processor, encode, collate
from feature_cache import FeatureCache
from supervised_loss import supervised_forward


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def consume_resume_request(output, stage, checkpoint):
    path = output / "resume_request.json"
    if not path.exists():
        return None
    request = json.loads(path.read_text())
    if (
        checkpoint is None
        or request.get("stage") != stage
        or request.get("checkpoint") != checkpoint.name
    ):
        raise ValueError("Resume settings do not match this stage and checkpoint")
    for name in ["micro_batch", "eval_batch"]:
        if type(request.get(name)) is not int or request[name] not in [1, 2, 4, 8]:
            raise ValueError(f"Invalid resume setting: {name}")
    if type(request.get("created_at_ns")) is not int:
        raise ValueError("Invalid resume request timestamp")
    history = output / f"resume-settings-{checkpoint.name}-{request['created_at_ns']}.json"
    if history.exists():
        raise ValueError("This resume request was already applied")
    path.replace(history)
    return request


def per_sample_loss(logits, labels):
    targets = labels[:, 1:]
    valid = targets != -100
    losses = torch.nn.functional.cross_entropy(
        logits[:, :-1][valid].float(), targets[valid], reduction="none"
    )
    result = torch.zeros(labels.shape[0], device=labels.device, dtype=losses.dtype)
    owners = torch.arange(labels.shape[0], device=labels.device)[:, None].expand_as(valid)[valid]
    result.scatter_add_(0, owners, losses)
    return result / valid.sum(1)


class SpeechDataset(torch.utils.data.Dataset):
    def __init__(self, root, rows, processor):
        self.root, self.rows, self.processor = root, rows, processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        audio, rate = sf.read(self.root / row["audio"], dtype="float32")
        if rate != 16000 or audio.ndim != 1 or not 0 < len(audio) <= 480000:
            raise ValueError(f"Invalid training audio: {row['sample_id']}")
        item = encode(self.processor, audio, rate, row)
        item["_draw_index"] = index
        item["_audio_key"] = row["sample_id"]
        if item["input_ids"].shape[1] > 2048:
            raise ValueError(f"Input exceeds 2048 tokens: {row['sample_id']}")
        return item


class PlannedTrainer(Trainer):
    draw_cursor = None
    projection_checked = False

    def _get_train_sampler(self):
        return torch.utils.data.SequentialSampler(self.train_dataset)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        indices = inputs.pop("_draw_index")
        keys = inputs.pop("_audio_key")
        if model.training:
            if self.draw_cursor is None:
                self.draw_cursor = self.state.global_step * 32
            expected = list(range(self.draw_cursor, self.draw_cursor + len(indices)))
            if indices != expected:
                raise ValueError(f"Draw order changed: {indices} != {expected}")
            self.draw_cursor += len(indices)
        labels = inputs.pop("labels")
        audio_embedding = model.get_base_model().model.embed_tokens_extend.audio_embed
        audio_embedding.feature_keys = keys
        try:
            per_sample, outputs = supervised_forward(model, inputs, labels)
            if model.training and not self.projection_checked:
                # Compare loss reductions on the same native logits. A second
                # stochastic forward would test model state as well as loss
                # equivalence, and can reject a correct reduction on resume.
                parameters = [p for p in model.parameters() if p.requires_grad]
                reference_losses = per_sample_loss(outputs.logits, labels)
                gradients = torch.autograd.grad(
                    reference_losses.sum(), parameters, allow_unused=True, retain_graph=True
                )
                expected = torch.cat(
                    [
                        (
                            g.detach().float().cpu() if g is not None else torch.zeros(p.shape)
                        ).flatten()
                        for p, g in zip(parameters, gradients)
                    ]
                )
                reference_losses = reference_losses.detach()
                del gradients
                gradients = torch.autograd.grad(
                    per_sample.sum(), parameters, allow_unused=True, retain_graph=True
                )
                actual = torch.cat(
                    [
                        (
                            g.detach().float().cpu() if g is not None else torch.zeros(p.shape)
                        ).flatten()
                        for p, g in zip(parameters, gradients)
                    ]
                )
                torch.testing.assert_close(
                    reference_losses, per_sample.detach(), atol=0.005, rtol=0.001
                )
                expected = expected.double()
                actual = actual.double()
                relative_error = ((expected - actual).norm() / expected.norm()).item()
                cosine = torch.nn.functional.cosine_similarity(expected, actual, dim=0).item()
                assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
                assert relative_error < 0.01 and cosine > 0.9999, (relative_error, cosine)
                (Path(self.args.output_dir) / "projection_audit.json").write_text(
                    json.dumps(
                        {
                            "status": "ok",
                            "step": self.state.global_step,
                            "relative_gradient_error": relative_error,
                            "gradient_cosine": cosine,
                            "native_projection_preserved": True,
                            "reference": "independent_loss_reduction_on_same_native_logits",
                            "full_loss_positions": labels[:, 1:].numel(),
                            "supervised_loss_positions": int(labels[:, 1:].ne(-100).sum()),
                        }
                    )
                )
                self.projection_checked = True
        finally:
            audio_embedding.feature_keys = None
        # Match micro-batch-1 semantics: each utterance has equal weight,
        # irrespective of transcript length, then accumulate exactly 32 draws.
        denominator = self.args.per_device_train_batch_size if model.training else len(indices)
        loss = per_sample.sum() / denominator
        return (loss, outputs) if return_outputs else loss


class Audit(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        # Trainer reloads the old metadata after constructing the new loader.
        # Record the explicit batch size used by this single-GPU process.
        state.train_batch_size = args.train_batch_size

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        if state.global_step:
            return
        grads = [(n, p.grad) for n, p in model.named_parameters() if p.requires_grad]
        assert grads and all(".lora_" in n and ".default." in n for n, g in grads)
        assert all(g is None or torch.isfinite(g).all() for n, g in grads)
        nonzero = [n for n, g in grads if g is not None and torch.count_nonzero(g).item()]
        assert nonzero, "No nonzero gradient on the new adapter"
        (Path(args.output_dir) / "gradient_audit.json").write_text(
            json.dumps({"status": "ok", "nonzero_modules": nonzero})
        )

    def on_log(self, args, state, control, logs=None, **kwargs):
        (Path(args.output_dir) / "progress.json").write_text(
            json.dumps(
                {
                    "step": state.global_step,
                    "max_steps": state.max_steps,
                    "timestamp": time.time(),
                    "logs": logs,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                }
            )
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument(
        "--stage",
        choices=["smoke", "final", "single-dataset", *[f"fold-{i}" for i in range(5)]],
        required=True,
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--train-manifest",
        type=Path,
        help="explicit frozen training manifest (required with --sampling-plan for single-dataset)",
    )
    p.add_argument(
        "--sampling-plan",
        type=Path,
        help="explicit pre-expanded draw plan (required with --train-manifest for single-dataset)",
    )
    p.add_argument(
        "--model-path",
        type=Path,
        help="explicit base checkpoint; defaults to root/weights/Phi-4-multimodal-instruct--<revision>",
    )
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--micro-batch", type=int, choices=[1, 2, 4, 8], default=4)
    p.add_argument("--eval-batch", type=int, choices=[1, 2, 4, 8], default=4)
    p.add_argument("--no-checkpointing", dest="checkpointing", action="store_false")
    p.add_argument(
        "--feature-cache",
        type=Path,
        help="Enable only after frozen train/eval feature equivalence was verified",
    )
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    root = args.root.resolve()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoints = sorted(out.glob("checkpoint-*"), key=lambda x: int(x.name.split("-")[-1]))
    resume_request = consume_resume_request(
        out, args.stage, checkpoints[-1] if args.resume and checkpoints else None
    )
    if resume_request:
        args.micro_batch = resume_request["micro_batch"]
        args.eval_batch = resume_request["eval_batch"]
        print("[resume-settings]", json.dumps(resume_request), flush=True)
    if bool(args.train_manifest) != bool(args.sampling_plan):
        raise ValueError("--train-manifest and --sampling-plan must be supplied together")
    if args.stage == "single-dataset" and not args.train_manifest:
        raise ValueError(
            "--stage single-dataset requires explicit --train-manifest and --sampling-plan"
        )
    research = root / "manifests/research"
    final = args.stage in {"final", "single-dataset"}
    fold = "fold-0" if args.stage == "smoke" else args.stage
    train = (
        args.train_manifest.resolve(strict=True)
        if args.train_manifest
        else research / ("final_train.jsonl" if final else f"{fold}/train.jsonl")
    )
    plan = (
        args.sampling_plan.resolve(strict=True)
        if args.sampling_plan
        else research / ("final_sampling_plan.jsonl" if final else f"{fold}/sampling_plan.jsonl")
    )
    dev = None if final else research / f"{fold}/dev.jsonl"
    original = read_rows(train)
    by_id = {r["sample_id"]: r for r in original}
    rows = [by_id[r["sample_id"]] for r in read_rows(plan)]
    dev_rows = read_rows(dev) if dev else []
    partial = args.stage == "smoke" or args.max_steps > 0
    if args.stage == "smoke":
        rows = rows[:64]
        inventory = read_rows(root / "manifests/audio_inventory.jsonl")
        longest = sorted(
            (r for r in inventory if r["sample_id"] in by_id),
            key=lambda r: r["frames"],
            reverse=True,
        )[:4]
        rows[-4:] = [by_id[r["sample_id"]] for r in longest]
        grouped = {
            d: [r for r in dev_rows if r["dataset"] == d]
            for d in sorted({r["dataset"] for r in dev_rows})
        }
        dev_rows = [r for group in grouped.values() for r in group[:8]]
    assert rows and all(r["is_disease"] for r in rows + dev_rows)
    set_seed(260905)
    base = (
        args.model_path.resolve(strict=True)
        if args.model_path
        else root / "weights/Phi-4-multimodal-instruct--93f923e1a7727d1c4f446756212d9d3e8fcc5d81"
    )
    processor = load_processor(base)
    model = load_model(base)
    if args.feature_cache:
        model.get_base_model().model.embed_tokens_extend.audio_embed.feature_cache = FeatureCache(
            args.feature_cache
        )
    if args.stage == "smoke" and args.micro_batch > 1:
        items = [SpeechDataset(root, rows, processor)[i] for i in range(args.micro_batch)]
        model.eval()

        def losses(batch):
            inputs = collate(batch)
            inputs.pop("_draw_index")
            inputs.pop("_audio_key")
            inputs = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            labels = inputs.pop("labels")
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                return per_sample_loss(model(**inputs).logits, labels).cpu()

        singles = torch.cat([losses([item]) for item in items])
        batched = losses(items)
        torch.testing.assert_close(batched, singles, atol=0.05, rtol=0.01)
        (out / "batch_audit.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "single_losses": singles.tolist(),
                    "batch_losses": batched.tolist(),
                }
            )
        )
        model.train()
    (out / "run_config.json").write_text(
        json.dumps(
            {
                "stage": args.stage,
                "train_rows": len(rows),
                "dev_rows": len(dev_rows),
                "seed": 260905,
                "train_manifest": str(train),
                "sampling_plan": str(plan),
                "model_path": str(base),
                "trainer_epochs": 1,
                "equivalent_sampling_rounds": 3,
                "batch_size": args.micro_batch,
                "gradient_accumulation": 32 // args.micro_batch,
                "effective_batch_size": 32,
                "eval_batch_size": args.eval_batch,
                "gradient_checkpointing": args.checkpointing,
                "feature_cache": str(args.feature_cache) if args.feature_cache else None,
                "resume_execution_request": resume_request,
                "logit_projection": "native_full",
                "fp32_loss_positions": "supervised_tokens_only",
                "source_sha256": {
                    name: digest(Path(__file__).resolve().parent / name)
                    for name in [
                        "train.py",
                        "phi4_model.py",
                        "feature_cache.py",
                        "supervised_loss.py",
                    ]
                },
                "lora_rank": 16,
                "lora_alpha": 32,
                "lora_dropout": 0.05,
                "learning_rate": 1e-4,
                "input_sha256": {str(x): digest(x) for x in [train, plan, dev] if x},
                "new_trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
                "partial_run": partial,
            },
            indent=2,
        )
    )
    settings = TrainingArguments(
        output_dir=str(out),
        num_train_epochs=1,
        per_device_train_batch_size=args.micro_batch,
        per_device_eval_batch_size=args.eval_batch,
        gradient_accumulation_steps=32 // args.micro_batch,
        learning_rate=1e-4,
        weight_decay=0.01,
        warmup_ratio=0.03,
        lr_scheduler_type="linear",
        max_grad_norm=1,
        optim="adamw_torch",
        bf16=True,
        gradient_checkpointing=args.checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps" if dev_rows else "no",
        eval_steps=1 if partial else 500,
        save_strategy="steps",
        save_steps=1 if partial else 500,
        save_total_limit=2,
        load_best_model_at_end=bool(dev_rows),
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        label_names=["labels"],
        dataloader_num_workers=args.workers,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        report_to=[],
        logging_steps=1 if partial else 25,
        seed=260905,
        data_seed=260905,
        max_steps=args.max_steps if args.max_steps > 0 else math.ceil(len(rows) / 32),
    )
    trainer = PlannedTrainer(
        model=model,
        args=settings,
        train_dataset=SpeechDataset(root, rows, processor),
        eval_dataset=SpeechDataset(root, dev_rows, processor) if dev_rows else None,
        data_collator=collate,
        processing_class=processor,
        callbacks=[Audit()],
    )
    # Native Phi computes a mean loss without consuming num_items_in_batch;
    # retain Trainer's normal gradient-accumulation division by 32.
    trainer.model_accepts_loss_kwargs = False
    trainer.train(
        resume_from_checkpoint=str(checkpoints[-1]) if args.resume and checkpoints else None
    )
    if not partial and trainer.draw_cursor != len(rows):
        raise ValueError("The full frozen draw plan was not consumed")
    trainer.save_model(str(out / "adapter"))
    processor.save_pretrained(str(out / "adapter"))
    trainer.save_state()
    (out / "training_complete.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "partial_run": partial,
                "global_step": trainer.state.global_step,
                "draws_consumed": trainer.draw_cursor,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "best_model_checkpoint": trainer.state.best_model_checkpoint,
                "best_metric": trainer.state.best_metric,
                "finished": time.time(),
            }
        )
    )


if __name__ == "__main__":
    main()
