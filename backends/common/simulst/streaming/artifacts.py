"""Bind the generated data and cached views to the selected model and backend."""

import json
from pathlib import Path

from simulst import SIZE
from .prepare import sha
from .tick_due import grouping_mode


def fingerprint(model, prepared):
    model = Path(model)
    files = sorted(
        p for p in model.iterdir() if p.suffix in {".safetensors", ".json", ".txt", ".jinja"}
    )
    if not (model / "config.json").is_file() or not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("Expected a local safetensors model with config.json")
    if (model / "decision.json").exists() or (model / "omni_lora.json").exists():
        raise ValueError("Start from an offline ASR translation model or the original Omni base")
    return {
        "size": SIZE,
        "model": {p.name: sha(p) for p in files},
        "prepared": {
            f: sha(prepared / f) for f in ("train.jsonl", "train.idx.npy", "train.lengths.npy")
        },
    }


def verify(cfg, count):
    spec = cfg["training"]["native_views"]
    root = Path(spec["path"])
    index = root / "verified.json"
    binding = root / "binding.json"
    if sha(index) != spec["sha"]:
        raise ValueError("View index changed")
    items = json.loads(index.read_bytes())
    metadata = json.loads(binding.read_bytes())
    trajectory = cfg["data"].get("trajectory", "adaptive")
    if (metadata.get("trajectory", "adaptive") != trajectory
            or cfg["training"]["tick_due"] != {"mode": grouping_mode(trajectory), "noise": "skip"}):
        raise ValueError("Trajectory or replay policy differs from the cache")
    if (
        sha(binding) != items["binding"]
        or metadata["count"] != count
        or len(items["items"]) != count
        or spec["kind"] not in ("raw", "write")
    ):
        raise ValueError("Invalid view index or binding")
    if metadata["inputs"] != fingerprint(cfg["model"]["path"], Path(cfg["data"]["prepared_dir"])):
        raise ValueError(
            "Model or prepared data changed. Precompute views again in a new directory."
        )
    return metadata["inputs"]
