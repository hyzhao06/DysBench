"""Fetch an exact base snapshot, the scoring encoder, or an adapter directory."""

import argparse
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
MODELS = json.loads((HERE / "configs/models.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=[*MODELS, "e5"])
    parser.add_argument("--adapter", choices=["pooled", "cdsd", "easycall", "torgo", "uaspeech"])
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument(
        "--adapter-repo",
        default=os.environ.get("DYSBENCH_ADAPTER_REPO"),
        help="Model Hub repository ID (default: DYSBENCH_ADAPTER_REPO).",
    )
    parser.add_argument(
        "--adapter-revision", help="Optional Hub commit for the adapter repository."
    )
    a = parser.parse_args()
    from huggingface_hub import snapshot_download

    directory = a.dest.resolve()
    if a.adapter_revision and not a.adapter:
        parser.error("--adapter-revision requires --adapter")
    if a.model == "e5":
        if a.adapter:
            parser.error("The scoring encoder has no adapter")
        snapshot_download(
            "intfloat/multilingual-e5-base",
            revision="d128750597153bb5987e10b1c3493a34e5a4502a",
            local_dir=directory,
            ignore_patterns=["onnx/*", "openvino/*", "*.bin"],
        )
    elif a.adapter:
        if not a.adapter_repo:
            parser.error("Set DYSBENCH_ADAPTER_REPO or supply --adapter-repo for adapter downloads")
        key = f"adapters/{a.model}/{a.adapter}"
        (info,) = [
            i for i in json.loads((HERE / "configs/adapters.json").read_text()) if i["path"] == key
        ]
        # Also accept pinned snapshots published before the adapters/ prefix.
        candidates = [key]
        if a.adapter_revision:
            candidates.append(key.removeprefix("adapters/"))
        snapshot_download(
            a.adapter_repo,
            revision=a.adapter_revision,
            allow_patterns=[
                f"{folder}/{filename}"
                for folder in candidates
                for filename in ("adapter_config.json", "adapter_model.safetensors")
            ],
            local_dir=directory,
        )
        for folder in candidates:
            target = directory / folder
            if (target / "adapter_model.safetensors").is_file():
                directory = target
                break
        else:
            raise FileNotFoundError(f"Adapter unavailable: {key}")
        digest = hashlib.sha256()
        with (directory / "adapter_model.safetensors").open("rb") as stream:
            for block in iter(lambda: stream.read(8388608), b""):
                digest.update(block)
        if digest.hexdigest() != info["sha256"]:
            raise RuntimeError("Unexpected adapter checksum")
        config = json.loads((directory / "adapter_config.json").read_text())
        if (
            config["base_model_name_or_path"] != MODELS[a.model]["repo"]
            or config["r"] != 16
            or config["lora_alpha"] != 32
        ):
            raise RuntimeError("Unexpected adapter configuration")
    else:
        info = MODELS[a.model]
        snapshot_download(info["repo"], revision=info["revision"], local_dir=directory)
    print(directory)


if __name__ == "__main__":
    main()
