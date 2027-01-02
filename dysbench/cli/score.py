"""Join the exact evaluation set to one model's output and score by corpus and group."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from dysbench.metrics.assistive import classify
from dysbench.metrics.edits import edit_counts, tokenize_characters, words
from dysbench.metrics.normalize import normalize_asr_v1
from dysbench.metrics.semantic import SemanticEncoderSpec, TransformersCosineSemScore

E5_REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"


def read(path):
    items = {}
    with path.open(encoding="utf8") as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            key = r["sample_id"]
            if not key or key in items:
                raise ValueError(f"Missing or duplicate ID in {path}")
            items[key] = r
    if not items:
        raise ValueError(f"Empty input {path}")
    return items


def compare(rows, outputs):
    if rows.keys() != outputs.keys():
        raise ValueError(
            f"Coverage mismatch: {len(rows.keys() - outputs.keys())} missing, {len(outputs.keys() - rows.keys())} extra"
        )
    scored = []
    speaker_groups = {}
    for key, r in rows.items():
        p = outputs[key]
        group = r["clinical_group"]
        speaker = (r["dataset"], r["speaker_id"])
        passages = r["dataset"] in {"germanpd", "pc_gita"}
        allowed = {"PD", "HC"} if passages else {"dysarthric", "control"}
        if group not in allowed:
            raise ValueError(f"Unexpected clinical group for {key}")
        if speaker_groups.setdefault(speaker, group) != group:
            raise ValueError(f"Conflicting speaker groups for {key}")
        for item in (r, p):
            if "is_disease" in item and item["is_disease"] != (group in {"dysarthric", "PD"}):
                raise ValueError(f"Inconsistent clinical flag for {key}")
        if (
            p.get("status", "ok") not in ("ok", "success")
            or p.get("audio_encoder_forwarded", True) is not True
        ):
            raise ValueError(f"Failed prediction or missing audio encoding for {key}")
        for field in (
            "reference",
            "language",
            "dataset",
            "speaker_id",
            "clinical_group",
        ):
            if field in p and p[field] != r[field]:
                raise ValueError(f"{field} mismatch for {key}")
        text = next((p[n] for n in ("transcript", "hypothesis", "prediction") if n in p), None)
        if not isinstance(text, str):
            raise ValueError(
                f"Missing prediction for {key}. Use an empty string for an empty answer."
            )
        lang = r["language"]
        ref, hyp = (normalize_asr_v1(t, language=lang) for t in (r["reference"], text))
        if not ref:
            raise ValueError(f"Empty normalized reference for {key}")
        w = edit_counts(words(ref, lang), words(hyp, lang))
        c = edit_counts(tokenize_characters(ref), tokenize_characters(hyp))
        scene, _ = classify(r["dataset"], r.get("source_native_label", ""), r["reference"])
        scored.append(
            dict(
                sample_id=key,
                dataset=r["dataset"],
                group=r["clinical_group"],
                speaker_id=r["speaker_id"],
                ref=ref,
                hyp=hyp,
                scene=scene,
                exact=int(ref == hyp),
                word_errors=w.errors,
                word_reference_tokens=w.reference_tokens,
                substitutions=w.substitutions,
                insertions=w.insertions,
                deletions=w.deletions,
                char_errors=c.errors,
                char_reference_tokens=c.reference_tokens,
            )
        )
    return scored


def aggregate(scored):
    groups = defaultdict(list)
    for r in scored:
        groups[(r["dataset"], r["group"], "all")].append(r)
        if r["scene"]:
            groups[(r["dataset"], r["group"], r["scene"])].append(r)
    report = []
    for (dataset, group, scene), block in sorted(groups.items()):

        def total(k, rows=block):
            return sum(r[k] for r in rows)

        n = len(block)
        report.append(
            dict(
                dataset=dataset,
                group=group,
                scene=scene,
                n=n,
                speakers=len({r["speaker_id"] for r in block}),
                words=total("word_reference_tokens"),
                errors=total("word_errors"),
                substitutions=total("substitutions"),
                deletions=total("deletions"),
                insertions=total("insertions"),
                wer=100 * total("word_errors") / total("word_reference_tokens"),
                cer=100 * total("char_errors") / total("char_reference_tokens"),
                em=100 * total("exact") / n,
                ser=100 * (n - total("exact")) / n,
                e5=total("e5") / n if "e5" in block[0] else None,
            )
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Aggregate JSON")
    parser.add_argument(
        "--samples", type=Path, help="Optional private per-sample JSONL with normalized text"
    )
    parser.add_argument("--encoder", type=Path, help="Local multilingual-e5-base directory")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    scored = compare(read(args.manifest), read(args.predictions))
    if args.encoder:
        spec = SemanticEncoderSpec(
            str(args.encoder.resolve(strict=True)), E5_REVISION, max_length=256
        )
        encoder = TransformersCosineSemScore(spec, device=args.device)
        scores = encoder.score_pairs(
            ["query: " + r["ref"] for r in scored],
            ["query: " + r["hyp"] for r in scored],
            batch_size=args.batch_size,
        )
        for r, s in zip(scored, scores, strict=True):
            r["e5"] = s
    report = aggregate(scored)
    if args.samples:
        args.samples.parent.mkdir(parents=True, exist_ok=True)
        with args.samples.open("w", encoding="utf8") as f:
            for r in scored:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    for r in report:
        sim = "–" if r["e5"] is None else f"{r['e5']:.3f}"
        print(r["dataset"], r["group"], r["scene"], r["n"], f"{r['wer']:.2f}/{sim}")


if __name__ == "__main__":
    main()
