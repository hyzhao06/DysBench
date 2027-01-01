"""Run one disjoint shard of the frozen test set with the final adapter."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import time

import soundfile as sf
import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from phi4_model import load_model, load_processor, encode, collate


# The audited healthy-control runner pads only sub-frame recordings.  Reuse
# that policy for an explicit control manifest while leaving every ordinary
# waveform byte-for-byte unchanged.
MIN_SAMPLES = 8000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument(
        "--manifest", type=Path, help="explicit frozen evaluation manifest; defaults to final_test"
    )
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--shards", type=int, default=6)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Check four dev utterances with a 32-token limit; never a full result",
    )
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--verify-batch-equivalence-count", type=int, default=0)
    args = p.parse_args()
    root = args.root.resolve()
    out = args.output.resolve()
    if args.batch_size <= 0 or args.verify_batch_equivalence_count < 0:
        raise ValueError("Invalid batch size or equivalence count")
    out.mkdir(parents=True, exist_ok=True)
    if args.smoke and args.manifest is not None:
        raise ValueError("--smoke cannot be combined with --manifest")
    manifest = (
        args.manifest.resolve(strict=True)
        if args.manifest is not None
        else root
        / "manifests/research"
        / ("fold-0/dev.jsonl" if args.smoke else "final_test.jsonl")
    )
    rows = [json.loads(x) for x in manifest.open()]
    if args.smoke:
        rows = [
            next(row for row in rows if row["dataset"] == dataset)
            for dataset in sorted({r["dataset"] for r in rows})
        ]
    if not 0 <= args.shard < args.shards:
        raise ValueError("Invalid shard index")
    chosen = [(i, r) for i, r in enumerate(rows) if i % args.shards == args.shard]
    adapter_file = args.adapter / "adapter_model.safetensors" if args.adapter else None
    config = {
        "adapter_sha256": hashlib.sha256(adapter_file.read_bytes()).hexdigest()
        if adapter_file
        else None,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "shard": args.shard,
        "shards": args.shards,
        "partial_run": args.smoke,
        "max_new_tokens": 32 if args.smoke else 256,
        "min_samples": MIN_SAMPLES if args.manifest is not None else None,
        "batch_size": args.batch_size,
        "verify_batch_equivalence_count": args.verify_batch_equivalence_count,
    }
    config_path = out / f"shard-{args.shard}.config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        immutable = set(config) - {"batch_size", "verify_batch_equivalence_count"}
        changed = {
            key: (previous.get(key), config.get(key))
            for key in immutable
            if previous.get(key) != config.get(key)
        }
        if changed:
            raise ValueError(f"Immutable inference settings changed across resume: {changed}")
        if previous != config:
            history = out / f"shard-{args.shard}.config_history.jsonl"
            with history.open("a") as stream:
                stream.write(
                    json.dumps({"changed_at": time.time(), "previous": previous, "current": config})
                    + "\n"
                )
    config_path.write_text(json.dumps(config, indent=2))
    journal = out / f"shard-{args.shard}.jsonl"
    completed = {}
    if journal.exists():
        # Accept only complete successful lines from this exact frozen shard.
        for line in journal.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") == "ok":
                completed[r["sample_id"]] = r
        expected = {r["sample_id"] for i, r in chosen}
        if not set(completed) <= expected:
            raise ValueError("Existing predictions belong to another shard")
        journal.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in completed.values())
        )
    base = args.base.resolve(strict=True)
    processor = load_processor(base)
    processor.tokenizer.padding_side = "left"
    model = load_model(base, train=False, device=args.device)
    if adapter_file is not None:
        adapter_state = load_file(str(adapter_file))
        if set(adapter_state) != set(get_peft_model_state_dict(model, adapter_name="default")):
            raise ValueError("Adapter tensor set does not match this experiment")
        result = set_peft_model_state_dict(model, adapter_state, adapter_name="default")
        if result.unexpected_keys:
            raise ValueError(result.unexpected_keys)
    model.eval()

    def load_audio(row):
        audio, rate = sf.read(root / row["audio"], dtype="float32")
        if rate != 16000 or audio.ndim != 1 or not len(audio):
            raise ValueError(row["sample_id"])
        if args.manifest is not None and len(audio) < MIN_SAMPLES:
            import numpy as np

            audio = np.pad(audio, (0, MIN_SAMPLES - len(audio)))
        return audio, rate

    def predict_one(row):
        audio, rate = load_audio(row)
        texts = []
        for start in range(0, len(audio), 480000):
            inputs = encode(processor, audio[start : start + 480000], rate, row, training=False)
            inputs = {
                k: v.to(args.device) if isinstance(v, torch.Tensor) else v
                for k, v in inputs.items()
            }
            with torch.inference_mode(), torch.autocast(args.device, dtype=torch.bfloat16):
                generated = model.generate(
                    **inputs,
                    max_new_tokens=config["max_new_tokens"],
                    do_sample=False,
                    num_beams=1,
                    eos_token_id=processor.tokenizer.eos_token_id,
                    use_cache=True,
                )
            texts.append(
                processor.tokenizer.decode(
                    generated[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
                ).strip()
            )
        return ("" if row["language"] == "zh" else " ").join(texts)

    def predict_batch(batch_rows):
        loaded = [load_audio(row) for row in batch_rows]
        if any(len(audio) > 480000 for audio, rate in loaded):
            return [predict_one(row) for row in batch_rows]
        items = [
            encode(processor, audio, rate, row, training=False)
            for row, (audio, rate) in zip(batch_rows, loaded, strict=True)
        ]
        inputs = collate(items, left_pad=True)
        inputs = {
            k: v.to(args.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()
        }
        width = inputs["input_ids"].shape[1]
        with torch.inference_mode(), torch.autocast(args.device, dtype=torch.bfloat16):
            generated = model.generate(
                **inputs,
                max_new_tokens=config["max_new_tokens"],
                do_sample=False,
                num_beams=1,
                eos_token_id=processor.tokenizer.eos_token_id,
                use_cache=True,
            )
        if generated.shape[0] != len(batch_rows):
            raise ValueError("Phi batch output count mismatch")
        return [
            processor.tokenizer.decode(value[width:], skip_special_tokens=True).strip()
            for value in generated
        ]

    effective_batch_size = args.batch_size
    if args.verify_batch_equivalence_count:
        canaries = []
        for index, row in chosen:
            audio, rate = load_audio(row)
            if len(audio) <= 480000:
                canaries.append(row)
            if len(canaries) == args.verify_batch_equivalence_count:
                break
        if len(canaries) != args.verify_batch_equivalence_count:
            raise ValueError("Not enough short rows for Phi batch equivalence canary")
        scalar = [predict_one(row) for row in canaries]
        batched = predict_batch(canaries)
        equivalent = scalar == batched
        if equivalent:
            audit_status = "ok"
        elif args.batch_size > 1:
            # Phi generation is padding-sensitive for some adapters.  Keep
            # the audited scalar outputs instead of retrying an invalid batch
            # path or silently accepting different hypotheses.
            effective_batch_size = 1
            audit_status = "mismatch_fallback_scalar"
        else:
            audit_status = "mismatch"
        (out / f"shard-{args.shard}.batch_audit.json").write_text(
            json.dumps(
                {
                    "schema_version": "audiobench.phi4_batch_equivalence.v1",
                    "status": audit_status,
                    "batch_size": args.batch_size,
                    "requested_batch_size": args.batch_size,
                    "effective_batch_size": effective_batch_size,
                    "sample_ids": [row["sample_id"] for row in canaries],
                    "scalar": scalar,
                    "batched": batched,
                    "finished": time.time(),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        if not equivalent and args.batch_size > 1:
            print(
                json.dumps(
                    {
                        "event": "batch_equivalence_mismatch",
                        "action": "fallback_to_scalar",
                        "model": "phi4",
                        "requested_batch_size": args.batch_size,
                    }
                ),
                flush=True,
            )
        elif not equivalent:
            raise ValueError("Phi batch equivalence canary did not match scalar generation")
    started = time.time()
    last_report = len(completed) // 100
    with journal.open("a", buffering=1) as stream:
        pending = deque((index, row) for index, row in chosen if row["sample_id"] not in completed)
        while pending:
            batch = [pending.popleft() for _ in range(min(effective_batch_size, len(pending)))]
            batch_rows = [row for index, row in batch]
            predictions = (
                predict_batch(batch_rows) if len(batch) > 1 else [predict_one(batch_rows[0])]
            )
            for (index, row), prediction in zip(batch, predictions, strict=True):
                record = {
                    k: row[k]
                    for k in ["sample_id", "dataset", "speaker_id", "language", "reference"]
                }
                record.update(inference_index=index, prediction=prediction, status="ok")
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                completed[row["sample_id"]] = record
            report = len(completed) // 100
            if report > last_report:
                last_report = report
                print(
                    json.dumps(
                        {
                            "completed": len(completed),
                            "total": len(chosen),
                            "elapsed": time.time() - started,
                        }
                    ),
                    flush=True,
                )
    if len(completed) != len(chosen):
        raise ValueError("Incomplete shard")
    (out / f"shard-{args.shard}.complete.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "partial_run": args.smoke,
                "rows": len(chosen),
                "finished": time.time(),
            }
        )
    )


if __name__ == "__main__":
    main()
