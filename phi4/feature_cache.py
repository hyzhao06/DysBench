"""Lossless cache for the frozen, deterministic speech encoder and projection."""

from collections import OrderedDict
import hashlib
import os
from pathlib import Path
import shutil

from safetensors.torch import load_file, save_file


class FeatureCache:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.memory = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key):
        if key in self.memory:
            self.memory.move_to_end(key)
            self.hits += 1
            return self.memory[key]
        path = self.path(key)
        if path.exists():
            value = load_file(str(path))["audio"]
            self.remember(key, value)
            self.hits += 1
            return value
        self.misses += 1
        return None

    def path(self, key):
        digest = hashlib.sha256(key.encode()).hexdigest()
        return self.root / digest[:2] / (digest + ".safetensors")

    def remember(self, key, value):
        self.memory[key] = value
        self.memory.move_to_end(key)
        if len(self.memory) > 2048:
            self.memory.popitem(last=False)

    def put(self, key, value):
        value = value.detach().cpu().contiguous()
        self.remember(key, value)
        path = self.path(key)
        # Leave room for six simultaneous optimizer/checkpoint saves.
        if path.exists() or shutil.disk_usage(self.root).free < 4 * 1024**3:
            return
        path.parent.mkdir(exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        save_file({"audio": value}, str(temporary))
        temporary.replace(path)
