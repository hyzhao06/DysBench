#!/usr/bin/env python3
"""Transcribe a manifest with a Step-Audio LoRA through its native HF model.

This is the direct-Transformers counterpart of ``serve_and_transcribe.py``.
It reuses the exact prompt, audio-feature accounting, LoRA adapter, and frozen
manifest contract, but avoids vLLM/CUDA-extension dependencies on new GPU
architectures.  Worker journals are compatible with the existing finalizers.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

from step_variant_loader import load_variant
from step_generation_cache import audit_native_cache
import re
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
SAMPLE_RATE = 16_000
AUDIO_PADDING_SAMPLES = 479
AUDIO_START_TOKEN_ID = 151688
MAX_AUDIO_CHUNK_SECONDS = 29.0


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


def feature_frame_count(waveform_samples: int) -> int:
    return (waveform_samples + AUDIO_PADDING_SAMPLES) // 160


def audio_token_count(feature_frames: int) -> int:
    usable = feature_frames - 2
    encoder_frames = (usable + 1) // 2 // 2
    return (encoder_frames - 1) // 2 + 1


def parse_generated_reply(
    raw: str, *, allow_missing_final_as_empty: bool = False
) -> tuple[str, str | None]:
    """Extract the final transcript without reinterpreting reasoning as ASR.

    A reply that opens a reasoning block but stops at EOT without ever opening
    the final-answer channel contains no defensible transcript.  Recovery may
    score that model outcome as an empty hypothesis while retaining the raw
    reply and an explicit warning; it must never promote the reasoning text to
    a transcript.
    """
    warning = None
    if "</think>" in raw:
        hypothesis = raw.split("</think>", 1)[1]
    elif "<think>" not in raw and "<|EOT|>" in raw:
        # The native HF generation path occasionally returns the
        # already-separated final channel directly instead of the vLLM
        # structured reasoning field.
        hypothesis = raw
    elif allow_missing_final_as_empty and "<think>" in raw and "</think>" not in raw:
        hypothesis = ""
        warning = "missing_final_channel_treated_as_empty"
    elif allow_missing_final_as_empty:
        # Some native-HF generations omit channel markers entirely and end
        # with reasoning prose.  There is no defensible transcript to recover
        # from such output, so retain the raw reply and score an empty
        # hypothesis under the same explicit recovery policy.
        hypothesis = ""
        warning = "missing_final_channel_treated_as_empty"
    else:
        raise ValueError(f"reply has ambiguous reasoning framing: {raw[:200]!r}")
    for token in ("<|EOT|>", "<|endoftext|>"):
        hypothesis = hypothesis.replace(token, "")
    hypothesis = re.sub(
        r"^<(?:中文|English|Italiano|Italian|Deutsch|German|Español|Spanish|英文|意大利文|德文|西班牙文)>\s*",
        "",
        hypothesis,
    ).strip()
    if not hypothesis and warning is None:
        if allow_missing_final_as_empty:
            warning = "empty_final_channel_treated_as_empty"
        else:
            raise ValueError("empty transcript")
    return hypothesis, warning


def waveform_chunk_ranges(sample_count: int) -> list[tuple[int, int]]:
    """Match serve_and_transcribe.py's fixed 29-second WAV chunking."""
    if sample_count <= 0:
        raise ValueError("audio waveform is empty")
    max_samples = int(MAX_AUDIO_CHUNK_SECONDS * SAMPLE_RATE)
    return [
        (start, min(start + max_samples, sample_count))
        for start in range(0, sample_count, max_samples)
    ]


def parse_memory_limits(raw: str, device_count: int) -> list[int]:
    try:
        values = [int(value.strip()) for value in raw.split(",")]
    except ValueError as exc:
        raise ValueError("GPU memory limits must be comma-separated integers") from exc
    if len(values) != device_count or any(value <= 0 for value in values):
        raise ValueError(f"expected {device_count} positive GPU memory limits, got {values}")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--worker-index", required=True, type=int)
    parser.add_argument("--worker-count", required=True, type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--device-map",
        choices=("single", "auto"),
        default="single",
        help="hardware placement only; prompt and decoding remain unchanged",
    )
    parser.add_argument(
        "--max-memory-per-gpu-mib",
        type=int,
        help="uniform Accelerate placement limit; required with --device-map auto",
    )
    parser.add_argument(
        "--max-memory-per-gpu-mib-list",
        help="comma-separated per-visible-GPU Accelerate placement limits",
    )
    parser.add_argument(
        "--cpu-max-memory-mib",
        type=int,
        help="CPU tier available to Accelerate auto placement; avoids disk/meta offload",
    )
    parser.add_argument(
        "--merge-adapter-before-dispatch",
        action="store_true",
        help="merge LoRA on CPU before Accelerate placement to avoid PEFT redispatch",
    )
    parser.add_argument(
        "--allow-missing-final-as-empty",
        action="store_true",
        help=(
            "record an EOT-terminated open reasoning block as an empty "
            "hypothesis; raw model output remains preserved"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0 <= args.worker_index < args.worker_count:
        raise ValueError("invalid worker index/count")
    if min(args.worker_count, args.batch_size, args.max_new_tokens) <= 0:
        raise ValueError("worker count, batch size, and token limit must be positive")
    if args.device_map == "auto" and not (
        args.max_memory_per_gpu_mib or args.max_memory_per_gpu_mib_list
    ):
        raise ValueError("--device-map auto requires GPU memory limits")
    if args.max_memory_per_gpu_mib and args.max_memory_per_gpu_mib_list:
        raise ValueError("uniform and per-GPU memory limits are mutually exclusive")
    if args.device_map == "single" and (
        args.max_memory_per_gpu_mib is not None
        or args.max_memory_per_gpu_mib_list is not None
        or args.cpu_max_memory_mib is not None
    ):
        raise ValueError("GPU memory limits are only valid with --device-map auto")
    if args.cpu_max_memory_mib is not None and args.cpu_max_memory_mib <= 0:
        raise ValueError("CPU memory limit must be positive")
    if args.merge_adapter_before_dispatch and (args.device_map != "auto" or args.adapter is None):
        raise ValueError("adapter pre-merge requires an adapter with device-map auto")
    project = args.project_root.resolve(strict=True)
    model_path = args.model.resolve(strict=True)
    adapter = args.adapter.resolve(strict=True) if args.adapter else None
    manifest = args.manifest.resolve(strict=True)
    output = args.output_root.resolve()
    if adapter is not None and not (adapter / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(adapter / "adapter_model.safetensors")

    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), trust_remote_code=True, local_files_only=True, use_fast=True
    )
    tokenizer.padding_side = "left"
    special = {
        name: tokenizer.convert_tokens_to_ids(token)
        for name, token in {
            "audio_start": "<audio_start>",
            "audio_end": "<audio_end>",
            "audio_patch": "<audio_patch>",
            "eot": "<|EOT|>",
        }.items()
    }
    if special["audio_start"] != AUDIO_START_TOKEN_ID or len(set(special.values())) != 4:
        raise RuntimeError(f"Step special-token resolution failed: {special}")
    if tokenizer.pad_token_id is None:
        raise RuntimeError("Step tokenizer has no pad token")

    placement: dict[str, Any] = {"device_map": {"": 0}}
    max_memory: dict[int | str, str] | None = None
    if args.device_map == "auto":
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            raise RuntimeError(
                "multi-GPU auto placement requires at least two visible CUDA devices"
            )
        limits = (
            parse_memory_limits(args.max_memory_per_gpu_mib_list, torch.cuda.device_count())
            if args.max_memory_per_gpu_mib_list
            else [args.max_memory_per_gpu_mib] * torch.cuda.device_count()
        )
        max_memory = {index: f"{limit}MiB" for index, limit in enumerate(limits)}
        if args.cpu_max_memory_mib is not None:
            max_memory["cpu"] = f"{args.cpu_max_memory_mib}MiB"
        placement = {"device_map": "auto", "max_memory": max_memory}
    if args.merge_adapter_before_dispatch:
        raise ValueError("Shared variant scoring does not pre-merge adapters")
    model = load_variant(model_path, adapter, placement)
    if not getattr(model.lm_head, "_only_final", False):
        model.lm_head.register_forward_pre_hook(
            lambda module, inputs: (inputs[0][:, -1:, :].contiguous(),)
        )
        model.lm_head._only_final = True
    cache_audited = False

    mel_filter = torch.from_numpy(
        librosa.filters.mel(sr=SAMPLE_RATE, n_fft=400, n_mels=128)
    ).float()
    hann_window = torch.hann_window(400)

    def prepare(row: dict[str, Any]) -> list[dict[str, Any]]:
        raw = Path(str(row["audio"]))
        audio_path = (raw if raw.is_absolute() else project / raw).resolve(strict=True)
        if audio_path.is_symlink() or not audio_path.is_relative_to(project):
            raise ValueError(f"audio path escaped project root: {audio_path}")
        waveform, sample_rate = sf.read(audio_path, dtype="float32", always_2d=False)
        if waveform.ndim == 2:
            waveform = waveform.mean(axis=1)
        if waveform.ndim != 1 or sample_rate != SAMPLE_RATE:
            raise ValueError(f"expected 16 kHz mono waveform: {audio_path}")
        prefix = tokenizer.encode("<|BOT|>human\n", add_special_tokens=False)
        language = str(row.get("language", "en")).split("-", 1)[0].lower()
        suffix = tokenizer.encode(
            PROMPTS.get(language, PROMPTS["en"]) + "<|EOT|><|BOT|>assistant\n<think>\n",
            add_special_tokens=False,
        )
        values = []
        for chunk_index, (start, end) in enumerate(waveform_chunk_ranges(len(waveform))):
            chunk = waveform[start:end]
            frame_count = feature_frame_count(len(chunk))
            if (frame_count + 1) // 2 > 1500:
                raise ValueError(
                    f"audio chunk exceeds Step context: {row['sample_id']}:{chunk_index}"
                )
            ids = (
                prefix
                + [special["audio_start"]]
                + [special["audio_patch"]] * audio_token_count(frame_count)
                + [special["audio_end"]]
                + suffix
            )
            waveform_tensor = torch.from_numpy(np.asarray(chunk, dtype=np.float32))
            padded = F.pad(waveform_tensor, (0, AUDIO_PADDING_SAMPLES))
            stft = torch.stft(padded, 400, 160, window=hann_window, return_complex=True)
            magnitudes = stft[..., :-1].abs().square()
            mel = mel_filter @ magnitudes
            log_spec = torch.clamp(mel, min=1e-10).log10()
            log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
            values.append(
                {
                    "row": row,
                    "chunk_index": chunk_index,
                    "ids": ids,
                    "mel": (log_spec + 4.0) / 4.0,
                    "frames": frame_count,
                }
            )
        return values

    def generate_values(
        values: list[dict[str, Any]],
    ) -> tuple[list[tuple[str, str, str | None]], float]:
        nonlocal cache_audited
        width = max(len(value["ids"]) for value in values)
        frames = max(value["mel"].shape[-1] for value in values)
        input_ids = torch.full((len(values), width), tokenizer.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(values), width), dtype=torch.long)
        wavs = torch.zeros((len(values), 128, frames), dtype=torch.float32)
        wav_lens = torch.empty(len(values), dtype=torch.long)
        for index, value in enumerate(values):
            length = len(value["ids"])
            input_ids[index, width - length :] = torch.tensor(value["ids"])
            attention_mask[index, width - length :] = 1
            wavs[index, :, : value["mel"].shape[-1]] = value["mel"]
            wav_lens[index] = value["frames"] - 2
        if not cache_audited:
            audit = audit_native_cache(
                model,
                input_ids.to("cuda:0"),
                attention_mask.to("cuda:0"),
                wavs.to("cuda:0"),
                wav_lens.to("cuda:0"),
            )
            write_json(worker_root / "audio_cache_audit.json", audit)
            cache_audited = True
        audio_calls = [0]

        def count_audio(*_args):
            audio_calls[0] += 1

        audio_hook = model.encoder.register_forward_hook(count_audio)
        started = time.monotonic()
        try:
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=input_ids.to("cuda:0"),
                    attention_mask=attention_mask.to("cuda:0"),
                    wavs=wavs.to("cuda:0"),
                    wav_lens=wav_lens.to("cuda:0"),
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    eos_token_id=special["eot"],
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )
        finally:
            audio_hook.remove()
        elapsed = time.monotonic() - started
        assert audio_calls[0] > 0, "Generation skipped the provided waveform"
        parts = []
        for sequence in generated[:, width:]:
            raw = tokenizer.decode(sequence, skip_special_tokens=False)
            hypothesis, parse_warning = parse_generated_reply(
                raw,
                allow_missing_final_as_empty=args.allow_missing_final_as_empty,
            )
            parts.append((raw, hypothesis, parse_warning))
        if len(parts) != len(values):
            raise RuntimeError("generation batch cardinality changed")
        return parts, elapsed

    def predict_batch(rows: list[dict[str, Any]]) -> list[tuple[str, str, str | None]]:
        prepared = [prepare(row) for row in rows]
        grouped: list[list[tuple[str, str, str | None]]]
        elapsed = 0.0
        if all(len(values) == 1 for values in prepared):
            # Preserve the original batching behavior for ordinary samples.
            parts, elapsed = generate_values([values[0] for values in prepared])
            grouped = [[part] for part in parts]
        else:
            grouped = [[] for values in prepared]
            windows = [(i, value) for i, values in enumerate(prepared) for value in values]
            window_limit = min(16, args.batch_size)
            for start in range(0, len(windows), window_limit):
                unit = windows[start : start + window_limit]
                transcripts, spent = generate_values([value for i, value in unit])
                elapsed += spent
                for (i, _), part in zip(unit, transcripts, strict=True):
                    grouped[i].append(part)
        results = []
        for parts in grouped:
            if not parts:
                raise RuntimeError("audio chunk grouping lost a row")
            warnings = [warning for _, _, warning in parts if warning is not None]
            results.append(
                (
                    "\n".join(raw for raw, _, _ in parts),
                    "".join(hypothesis for _, hypothesis, _ in parts),
                    ";".join(warnings) or None,
                )
            )
        if len(results) != len(rows):
            raise RuntimeError("generation batch cardinality changed")
        print(
            json.dumps(
                {"event": "batch", "rows": len(rows), "seconds": elapsed, "at": now()},
                ensure_ascii=False,
            ),
            flush=True,
        )
        return results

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
    launch = {
        "schema_version": "audiobench.step_lora_transformers_worker.v1",
        "audio_binding": "wav retained for empty-cache prefill; native decoder cache forwarded",
        "status": "transcribing",
        "started_at": now(),
        "hostname": socket.gethostname(),
        "worker_id": worker_id,
        "adapter": str(adapter) if adapter else None,
        "adapter_model_sha256": sha256(adapter / "adapter_model.safetensors") if adapter else None,
        "model": str(model_path),
        "manifest": str(manifest),
        "batch_size": args.batch_size,
        "device_map": args.device_map,
        "visible_cuda_devices": torch.cuda.device_count(),
        "max_memory_per_gpu_mib": args.max_memory_per_gpu_mib,
        "max_memory_per_gpu_mib_list": args.max_memory_per_gpu_mib_list,
        "cpu_max_memory_mib": args.cpu_max_memory_mib,
        "merge_adapter_before_dispatch": args.merge_adapter_before_dispatch,
        "hf_device_map": {
            str(key): str(value) for key, value in getattr(model, "hf_device_map", {}).items()
        },
        "assigned": len(assigned),
        "resumed_successes": len(completed),
    }
    write_json(worker_root / "state.json", launch)
    failures = 0
    for start in range(0, len(pending), args.batch_size):
        batch = pending[start : start + args.batch_size]
        try:
            outputs = predict_batch(batch)
            groups = [(batch, outputs)]
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or len(batch) == 1:
                raise
            torch.cuda.empty_cache()
            groups = [([row], predict_batch([row])) for row in batch]
        for group_rows, group_outputs in groups:
            durable_batch = []
            for row, (raw, hypothesis, parse_warning) in zip(
                group_rows, group_outputs, strict=True
            ):
                record = {
                    "schema_version": "audiobench.step_lora_transcription.v1",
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
                    "audio_encoder_forwarded": True,
                    "raw_reply": raw,
                    "reasoning": "",
                    "parse_warning": parse_warning,
                    "worker_id": worker_id,
                    "finished_at": now(),
                }
                durable_batch.append(record)
                completed.add(record["sample_id"])
            # One fsync per journal and inference batch preserves a durable
            # resume boundary without stalling the paid GPU for every row.
            append_jsonl_many(predictions, durable_batch)
            append_jsonl_many(attempts, durable_batch)
        write_json(
            worker_root / "state.json",
            {**launch, "canonical_successes": len(completed), "updated_at": now()},
        )

    canonical = sum(1 for row in assigned if str(row["sample_id"]) in completed)
    receipt = {
        **launch,
        "status": "ok" if canonical == len(assigned) and failures == 0 else "incomplete",
        "finished_at": now(),
        "canonical_successes": canonical,
        "unresolved_failures": failures,
        "predictions": str(predictions),
        "attempts": str(attempts),
    }
    write_json(receipt_path, receipt)
    write_json(worker_root / "state.json", receipt)
    return 0 if receipt["status"] == "ok" else 3


if __name__ == "__main__":
    plan = os.environ.get("STEP_VARIANTS_PLAN")
    if plan:
        common = list(sys.argv)

        def set_arg(argv, name, value):
            if name in argv:
                i = argv.index(name)
                del argv[i : i + 2]
            if value is not None:
                argv.extend([name, str(value)])

        for condition in json.loads(Path(plan).read_text()):
            sys.argv = list(common)
            set_arg(sys.argv, "--adapter", condition.get("adapter"))
            set_arg(sys.argv, "--output-root", condition["output_root"])
            code = main()
            if code:
                raise SystemExit(code)
    else:
        raise SystemExit(main())
