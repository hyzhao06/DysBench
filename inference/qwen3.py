#!/usr/bin/env python3
"""Resume-safe Qwen3-Omni LoRA transcription on a frozen manifest.

The model/processor path is the same native Transformers path used by the
repository's formal Qwen3 runner.  This entry point adds only a PEFT adapter,
manifest sharding, and durable journals for the fine-tuned experiments.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import socket
import time
from typing import Any


PROMPTS = {
    "en": "Transcribe the speech exactly. Return only the transcription, with no explanation.",
    "zh": "请准确转写音频中的语音。只返回转写文本，不要解释。",
    "it": "Trascrivi esattamente il parlato. Restituisci solo la trascrizione, senza spiegazioni.",
    "de": "Transkribiere die Sprache genau. Gib nur die Transkription ohne Erklärung zurück.",
    "es": "Transcribe el habla exactamente. Devuelve solo la transcripción, sin explicaciones.",
}
GROUP_ORDER = (
    ("cdsd", "zh"),
    ("uaspeech", "en"),
    ("easycall", "it"),
    ("torgo", "en"),
    ("germanpd", "de"),
    ("pc_gita", "es"),
)
SHORT_MAX_SECONDS = 8.0


class BatchContractError(RuntimeError):
    """A deterministic batch-policy violation that must never be split away."""


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_number} is not an object")
                rows.append(value)
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def append_jsonl(path: Path, value: Any) -> None:
    append_jsonl_many(path, [value])


def append_jsonl_many(path: Path, values: list[Any]) -> None:
    if not values:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n" for value in values
    ).encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(descriptor, payload)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--batch-plan", required=True, type=Path)
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--worker-index", required=True, type=int)
    parser.add_argument("--worker-count", required=True, type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=448)
    parser.add_argument(
        "--device-map",
        choices=("single", "auto"),
        default="single",
        help="hardware placement only; decoding and batch policy are unchanged",
    )
    parser.add_argument(
        "--max-memory-per-gpu-mib",
        type=int,
        help="uniform Accelerate placement limit; required with --device-map auto",
    )
    parser.add_argument(
        "--max-memory-json",
        help="optional JSON object mapping every visible GPU index to MiB",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0 <= args.worker_index < args.worker_count:
        raise ValueError("invalid worker index/count")
    if min(args.worker_count, args.batch_size, args.max_new_tokens) <= 0:
        raise ValueError("worker count, batch size and token limit must be positive")
    if args.batch_size != 8:
        raise ValueError("Qwen3 formal short-audio batch size is frozen at 8")
    if args.max_memory_per_gpu_mib and args.max_memory_json:
        raise ValueError("choose only one max-memory option")
    if args.device_map == "auto" and not (args.max_memory_per_gpu_mib or args.max_memory_json):
        raise ValueError("--device-map auto requires a max-memory option")
    if args.device_map == "single" and (
        args.max_memory_per_gpu_mib is not None or args.max_memory_json
    ):
        raise ValueError("max-memory options are only valid with --device-map auto")
    project = args.project_root.resolve(strict=True)
    model_path = args.model.resolve(strict=True)
    adapter = args.adapter.resolve(strict=True) if args.adapter else None
    manifest = args.manifest.resolve(strict=True)
    batch_plan = args.batch_plan.resolve(strict=True)
    output = args.output_root.resolve()
    if adapter is not None and not (adapter / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(adapter / "adapter_model.safetensors")

    import numpy as np
    from peft import PeftModel
    import soundfile as sf
    import torch
    from transformers import (
        Qwen3OmniMoeConfig,
        Qwen3OmniMoeForConditionalGeneration,
        Qwen3OmniMoeProcessor,
    )

    config = Qwen3OmniMoeConfig.from_pretrained(
        str(model_path), local_files_only=True, enable_audio_output=False
    )
    placement: dict[str, Any] = {"device_map": {"": 0}}
    if args.device_map == "auto":
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            raise RuntimeError(
                "multi-GPU auto placement requires at least two visible CUDA devices"
            )
        if args.max_memory_json:
            raw_memory = json.loads(args.max_memory_json)
            if not isinstance(raw_memory, dict) or not raw_memory:
                raise ValueError("--max-memory-json must be a non-empty object")
            gpu_memory = {int(index): int(value) for index, value in raw_memory.items()}
            if set(gpu_memory) != set(range(torch.cuda.device_count())) or any(
                value <= 0 for value in gpu_memory.values()
            ):
                raise ValueError("max-memory JSON must give positive MiB for every visible GPU")
        else:
            gpu_memory = {
                index: args.max_memory_per_gpu_mib for index in range(torch.cuda.device_count())
            }
        placement = {
            "device_map": "auto",
            "max_memory": {index: f"{value}MiB" for index, value in gpu_memory.items()},
        }
    base = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        str(model_path),
        local_files_only=True,
        config=config,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        **placement,
    )
    if hasattr(base, "disable_talker"):
        base.disable_talker()
    model = (
        PeftModel.from_pretrained(base, str(adapter), local_files_only=True)
        if adapter is not None
        else base
    )
    model.eval()
    model.config.use_cache = True
    processor = Qwen3OmniMoeProcessor.from_pretrained(str(model_path), local_files_only=True)
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"

    def model_device() -> Any:
        device = getattr(model, "device", None)
        if device is not None and str(device) != "meta":
            return device
        for parameter in model.parameters():
            if str(parameter.device) != "meta":
                return parameter.device
        raise RuntimeError("Qwen3 model has no materialized input device")

    def move_inputs(inputs: Any) -> dict[str, Any]:
        device = model_device()
        values: dict[str, Any] = {}
        for key, value in dict(inputs).items():
            if not hasattr(value, "to"):
                values[key] = value
            elif value.is_floating_point():
                values[key] = value.to(device=device, dtype=torch.bfloat16)
            else:
                values[key] = value.to(device)
        return values

    def resolve_audio(row: dict[str, Any]) -> Path:
        raw = Path(str(row["audio"]))
        path = (raw if raw.is_absolute() else project / raw).resolve(strict=True)
        if path.is_symlink() or not path.is_relative_to(project):
            raise ValueError(f"audio path escaped project root: {path}")
        return path

    def load_audio(row: dict[str, Any]) -> np.ndarray:
        path = resolve_audio(row)
        audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if audio.ndim != 1 or sample_rate != 16_000:
            raise ValueError(f"expected 16 kHz mono waveform: {path}")
        return np.asarray(audio, dtype=np.float32)

    def predict_batch(rows: list[dict[str, Any]]) -> list[str]:
        audios = [load_audio(row) for row in rows]
        pairs = {
            (str(row.get("dataset")), str(row.get("language", "")).split("-", 1)[0].lower())
            for row in rows
        }
        if len(pairs) != 1 or next(iter(pairs)) not in GROUP_ORDER:
            raise BatchContractError(f"Qwen3 batch is not homogeneous: {sorted(pairs)}")
        if len(rows) > 1 and any(len(audio) / 16_000 > SHORT_MAX_SECONDS for audio in audios):
            raise BatchContractError("Qwen3 long audio must use a scalar leaf")
        conversations = []
        for row, audio in zip(rows, audios, strict=True):
            language = str(row.get("language", "en")).split("-", 1)[0].lower()
            conversations.append(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio", "audio": audio},
                            {"type": "text", "text": PROMPTS.get(language, PROMPTS["en"])},
                        ],
                    }
                ]
            )
        rendered = [
            processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
            for conversation in conversations
        ]
        inputs = processor(
            text=rendered,
            audio=audios,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
            audio_kwargs={"truncation": False},
        )
        prompt_width = int(inputs["input_ids"].shape[1])
        started = time.monotonic()
        with torch.inference_mode():
            generated = model.generate(
                **move_inputs(inputs),
                use_audio_in_video=False,
                return_audio=False,
                do_sample=False,
                num_beams=1,
                thinker_max_new_tokens=args.max_new_tokens,
            )
        sequences = getattr(generated, "sequences", generated)
        if isinstance(generated, tuple):
            sequences = generated[0]
        decoded = processor.batch_decode(
            sequences[:, prompt_width:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        values = [str(value).strip() for value in decoded]
        if len(values) != len(rows):
            raise BatchContractError("Qwen3 batch decode returned empty or changed cardinality")
        print(
            json.dumps(
                {
                    "event": "batch",
                    "rows": len(rows),
                    "seconds": time.monotonic() - started,
                    "at": now(),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return values

    all_rows = read_jsonl(manifest)
    assigned = [
        row
        for position, row in enumerate(all_rows)
        if position % args.worker_count == args.worker_index
    ]
    worker_id = f"worker-{args.worker_index:03d}-of-{args.worker_count:03d}"
    worker_root = output / "transcripts/workers" / worker_id
    predictions = worker_root / "predictions.jsonl"
    attempts = worker_root / "attempts.jsonl"
    receipt_path = worker_root / "receipt.json"
    completed: set[str] = set()
    if predictions.is_file():
        for row in read_jsonl(predictions):
            if row.get("status") != "success":
                raise ValueError("existing canonical journal contains a failure")
            sample_id = str(row["sample_id"])
            if sample_id in completed:
                raise ValueError(f"duplicate existing prediction: {sample_id}")
            completed.add(sample_id)
    pending = [row for row in assigned if str(row["sample_id"]) not in completed]
    manifest_by_id = {str(row["sample_id"]): row for row in all_rows}
    if len(manifest_by_id) != len(all_rows):
        raise BatchContractError("test manifest contains duplicate sample IDs")
    plan_rows = read_jsonl(batch_plan)
    plan_ids = [str(row.get("sample_id")) for row in plan_rows]
    if (
        len(plan_rows) != len(all_rows)
        or len(plan_ids) != len(set(plan_ids))
        or set(plan_ids) != set(manifest_by_id)
    ):
        raise BatchContractError("Qwen3 batch plan does not exactly cover the manifest")
    assigned_ids = {str(row["sample_id"]) for row in assigned}
    pending_ids = {str(row["sample_id"]) for row in pending}
    leaves: dict[int, list[dict[str, Any]]] = {}
    long_audio_rows = 0
    for plan_row in plan_rows:
        sample_id = str(plan_row["sample_id"])
        if sample_id not in assigned_ids:
            continue
        dataset = str(plan_row.get("dataset"))
        language = str(plan_row.get("language"))
        tier = str(plan_row.get("tier"))
        pair = (dataset, language)
        if pair not in GROUP_ORDER:
            raise BatchContractError(f"unsupported plan dataset/language pair: {pair}")
        expected_tier = (
            "short_le_8s"
            if float(plan_row.get("duration_seconds", -1)) <= SHORT_MAX_SECONDS
            else "long_gt_8s"
        )
        if tier != expected_tier:
            raise BatchContractError(f"duration tier mismatch for {sample_id}")
        if tier == "long_gt_8s":
            long_audio_rows += 1
        if sample_id in pending_ids:
            leaves.setdefault(int(plan_row["leaf_index"]), []).append(manifest_by_id[sample_id])
    batches = [leaves[index] for index in sorted(leaves) if leaves[index]]
    for batch in batches:
        if len(batch) > 8:
            raise BatchContractError("planned Qwen3 leaf exceeds batch size 8")
    launch = {
        "schema_version": "audiobench.qwen3_lora_transformers_worker.v1",
        "status": "transcribing",
        "started_at": now(),
        "hostname": socket.gethostname(),
        "worker_id": worker_id,
        "adapter": str(adapter) if adapter else None,
        "adapter_model_sha256": sha256(adapter / "adapter_model.safetensors") if adapter else None,
        "model": str(model_path),
        "manifest": str(manifest),
        "batch_plan": str(batch_plan),
        "batch_plan_sha256": sha256(batch_plan),
        "batch_size": args.batch_size,
        "device_map": args.device_map,
        "visible_cuda_devices": torch.cuda.device_count(),
        "max_memory_per_gpu_mib": args.max_memory_per_gpu_mib,
        "max_memory_json": args.max_memory_json,
        "hf_device_map": {
            str(key): str(value) for key, value in getattr(base, "hf_device_map", {}).items()
        },
        "batch_policy": {
            "schema_version": "audiobench.qwen3_batch_policy.v1",
            "group_order": [
                {"dataset": dataset, "language": language} for dataset, language in GROUP_ORDER
            ],
            "tiers": [
                {"tier_id": "short_le_8s", "max_duration_sec": 8.0, "batch_size": 8},
                {"tier_id": "long_gt_8s", "max_duration_sec": None, "batch_size": 1},
            ],
            "split_policy": "stable_binary_v1",
        },
        "planned_leaves": len(batches),
        "long_audio_rows": long_audio_rows,
        "assigned": len(assigned),
        "resumed_successes": len(completed),
    }
    write_json(worker_root / "state.json", launch)

    def predict_with_stable_split(
        batch: list[dict[str, Any]],
    ) -> list[tuple[list[dict[str, Any]], list[str]]]:
        try:
            return [(batch, predict_batch(batch))]
        except BatchContractError:
            raise
        except RuntimeError:
            if len(batch) == 1:
                raise
            torch.cuda.empty_cache()
            midpoint = len(batch) // 2
            return predict_with_stable_split(batch[:midpoint]) + predict_with_stable_split(
                batch[midpoint:]
            )

    for batch in batches:
        groups = predict_with_stable_split(batch)
        for group_rows, group_outputs in groups:
            durable_batch = []
            for row, hypothesis in zip(group_rows, group_outputs, strict=True):
                record = {
                    "schema_version": "audiobench.qwen3_lora_transcription.v1",
                    "status": "success",
                    "sample_id": str(row["sample_id"]),
                    "cohort": args.cohort,
                    "manifest": str(manifest),
                    "audio": row["audio"],
                    "dataset": row.get("dataset"),
                    "speaker_id": row.get("speaker_id"),
                    "language": row.get("language"),
                    "reference": row.get("reference"),
                    "hypothesis": hypothesis,
                    "worker_id": worker_id,
                    "finished_at": now(),
                }
                durable_batch.append(record)
                completed.add(record["sample_id"])
            append_jsonl_many(predictions, durable_batch)
            append_jsonl_many(attempts, durable_batch)
        write_json(
            worker_root / "state.json",
            {**launch, "canonical_successes": len(completed), "updated_at": now()},
        )

    canonical = sum(1 for row in assigned if str(row["sample_id"]) in completed)
    receipt = {
        **launch,
        "status": "ok" if canonical == len(assigned) else "incomplete",
        "finished_at": now(),
        "canonical_successes": canonical,
        "unresolved_failures": 0,
        "predictions": str(predictions),
        "attempts": str(attempts),
    }
    write_json(receipt_path, receipt)
    write_json(worker_root / "state.json", receipt)
    return 0 if receipt["status"] == "ok" else 3


if __name__ == "__main__":
    raise SystemExit(main())
