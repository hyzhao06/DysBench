#!/usr/bin/env python3
"""Record WAV format, duration and bytes for reproducible training eligibility."""

from __future__ import annotations

import argparse
import hashlib
import json
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    rows = sorted(
        (json.loads(line) for line in args.candidate.open() if line.strip()),
        key=lambda r: r["audio"],
    )

    def inspect(row):
        path = args.package_root / row["audio"]
        with wave.open(str(path), "rb") as audio:
            frames, sr, channels, width = (
                audio.getnframes(),
                audio.getframerate(),
                audio.getnchannels(),
                audio.getsampwidth(),
            )
            if (sr, channels, width, audio.getcomptype()) != (16000, 1, 2, "NONE") or frames <= 0:
                raise ValueError(f"invalid audio contract: {path}")
        h = hashlib.sha256()
        with path.open("rb") as handle:
            while block := handle.read(1024 * 1024):
                h.update(block)
        return {
            "sample_id": row["sample_id"],
            "audio": row["audio"],
            "frames": frames,
            "sampling_rate": sr,
            "channels": channels,
            "sample_width": width,
            "duration_seconds": frames / sr,
            "sha256": h.hexdigest(),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        ThreadPoolExecutor(max_workers=args.workers) as pool,
        args.output.open("w", encoding="utf-8") as handle,
    ):
        for record in pool.map(inspect, rows):
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"rows": len(rows), "output": str(args.output)}))


if __name__ == "__main__":
    main()
