"""Command-line interface for the DysBench benchmark."""

import argparse
import sys
from importlib import import_module

COMMANDS = {
    "fetch": ("cli.fetch", "Download a checkpoint, scoring encoder or adapter"),
    "transcribe": ("cli.transcribe", "Decode a test manifest with a base or adapted model"),
    "score": ("cli.score", "Calculate metrics by corpus and clinical group"),
    "train": ("cli.train", "Prepare or run a LoRA training job"),
    "manifest": ("data.manifest", "Build the core candidate manifest"),
    "inventory": ("data.inventory", "Verify audio format, duration and hashes"),
    "split": ("data.split", "Create speaker partitions and eligibility reports"),
}


def main():
    parser = argparse.ArgumentParser(prog="python -m dysbench", description=__doc__)
    actions = parser.add_subparsers(title="commands", dest="command", required=True)
    for name, (_, desc) in COMMANDS.items():
        actions.add_parser(name, help=desc, add_help=False)
    opts = parser.parse_args(sys.argv[1:2])
    module = import_module("dysbench." + COMMANDS[opts.command][0])
    sys.argv = [f"{parser.prog} {opts.command}", *sys.argv[2:]]
    module.main()


if __name__ == "__main__":
    main()
