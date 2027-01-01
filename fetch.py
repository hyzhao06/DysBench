"""Fetch an exact base snapshot, the scoring encoder, or an adapter directory."""

import argparse
from pathlib import Path
import json
import hashlib
from huggingface_hub import snapshot_download

HERE = Path(__file__).resolve().parent
MODELS = json.loads((HERE / "configs/models.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=[*MODELS, "e5"])
    parser.add_argument("--adapter", choices=["pooled", "cdsd", "easycall", "torgo", "uaspeech"])
    parser.add_argument("--dest", type=Path, required=True)
    a = parser.parse_args()
    directory = a.dest.resolve()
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
        key = f"{a.model}/{a.adapter}"
        (info,) = [
            i for i in json.loads((HERE / "configs/adapters.json").read_text()) if i["path"] == key
        ]
        snapshot_download(
            "Xelara/DysBench-LoRA",
            allow_patterns=[f"{key}/adapter_config.json", f"{key}/adapter_model.safetensors"],
            local_dir=directory,
        )
        directory = directory / key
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
