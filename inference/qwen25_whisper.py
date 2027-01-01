#!/usr/bin/env python3
"""Resume-safe arbitrary-manifest inference for base or LoRA Qwen2.5/Whisper."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import traceback


import runners as impl

ROOT = Path.cwd()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("qwen25", "whisper"), required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype", choices=("auto", "bfloat16", "float16", "float32"), default="bfloat16"
    )
    parser.add_argument("--max-memory")
    parser.add_argument("--max-new-tokens", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count or args.batch_size <= 0:
        raise ValueError("invalid shard or batch settings")
    base = args.base.resolve(strict=True)
    adapter = args.adapter.resolve(strict=True) if args.adapter else None
    manifest = args.manifest.resolve(strict=True)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(manifest)
    chosen = [row for index, row in enumerate(rows) if index % args.shard_count == args.shard_index]
    expected = {str(row["sample_id"]) for row in chosen}
    completed = {}
    if output.is_file():
        for row in read_jsonl(output):
            if row.get("status") == "ok" and str(row.get("sample_id")) in expected:
                completed[str(row["sample_id"])] = row

    runner = impl.build_runner(
        args.model, base, adapter, args.device, args.dtype, args.max_new_tokens, args.max_memory
    )
    started = time.time()
    with output.open("w", encoding="utf-8", buffering=1) as handle:
        pending = []

        def flush() -> None:
            nonlocal pending
            if not pending:
                return
            try:
                hypotheses = (
                    runner.predict_batch(pending, args.project_root.resolve())
                    if len(pending) > 1
                    else [runner.predict(pending[0], args.project_root.resolve())]
                )
                if len(hypotheses) != len(pending):
                    raise ValueError("batch output cardinality mismatch")
                results = [
                    (row, str(text).strip(), None)
                    for row, text in zip(pending, hypotheses, strict=True)
                ]
            except Exception:
                results = []
                for row in pending:
                    try:
                        results.append(
                            (row, runner.predict(row, args.project_root.resolve()), None)
                        )
                    except Exception as item_exc:
                        error = f"{type(item_exc).__name__}: {item_exc}"
                        if os.environ.get("AUDIOBENCH_DEBUG_TRACEBACK") == "1":
                            error += "\n" + traceback.format_exc()
                        results.append((row, None, error))
            for row, transcript, error in results:
                record = {
                    **row,
                    "model": args.model,
                    "adapter": str(adapter) if adapter else None,
                    "transcript": transcript,
                    "status": "ok" if error is None else "failed",
                    "error": error,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                completed[str(row["sample_id"])] = record
            pending = []

        for row in chosen:
            sample_id = str(row["sample_id"])
            if sample_id in completed:
                handle.write(json.dumps(completed[sample_id], ensure_ascii=False) + "\n")
                continue
            pending.append(row)
            if len(pending) >= args.batch_size:
                flush()
                print(
                    json.dumps(
                        {"completed": len(completed), "total": len(chosen), "model": args.model}
                    ),
                    flush=True,
                )
        flush()
    final = read_jsonl(output)
    receipt = {
        "schema_version": "audiobench.onevoice_transformers_inference.v1",
        "created_at": utc_now(),
        "status": "ok"
        if len(final) == len(chosen) and all(row.get("status") == "ok" for row in final)
        else "failed",
        "model": args.model,
        "base": str(base),
        "adapter": str(adapter) if adapter else None,
        "device": args.device,
        "dtype": args.dtype,
        "max_memory": args.max_memory,
        "adapter_application": (
            "peft_cpu_merge_then_dispatch"
            if args.model == "qwen25"
            and adapter is not None
            and args.device == "auto"
            and args.max_memory
            and "cpu" in json.loads(args.max_memory)
            else "merged"
            if adapter is not None
            else "base"
        ),
        "manifest": str(manifest),
        "manifest_sha256": sha256(manifest),
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "rows": len(final),
        "successful": sum(row.get("status") == "ok" for row in final),
        "failed": sum(row.get("status") != "ok" for row in final),
        "elapsed_seconds": time.time() - started,
        "output": str(output),
        "output_sha256": sha256(output),
    }
    output.with_suffix(output.suffix + ".receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
