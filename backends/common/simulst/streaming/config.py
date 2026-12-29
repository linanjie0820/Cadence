"""Independent streaming configuration; the offline loader remains unchanged."""

from __future__ import annotations

import copy
import math
import re
from pathlib import Path

import yaml


def _merge(base, extra):
    result = copy.deepcopy(base)
    for key, value in extra.items():
        result[key] = (
            _merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else copy.deepcopy(value)
        )
    return result


def _read(path, seen=()):
    path = Path(path).expanduser().resolve()
    if path in seen:
        raise ValueError("Cyclic YAML extends")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a mapping")
    parent = cfg.pop("extends", None)
    if parent:
        cfg = _merge(_read(path.parent / parent, (*seen, path)), cfg)
    return cfg


def submission_hop(cfg):
    """Samples of new audio in a complete rolling-encoder turn."""
    stream = cfg["streaming"]
    rate = cfg["data"]["audio"]["sample_rate"]
    if rate != 16000 or stream["history_ms"] != 8000:
        raise ValueError("Rolling encoding requires 16 kHz audio and 8 s of history")
    ms = stream["submit_ms"]
    if type(ms) is not int or not 0 < ms <= stream["history_ms"]:
        raise ValueError("submit_ms must be a positive integer within the encoder history")
    from .cadence import SCALES, acoustic_block_ms, block_causal

    scales = stream.get("train_submit_ms")
    if block_causal(cfg):
        if ms not in SCALES or (
            scales is not None
            and (
                not isinstance(scales, list)
                or not scales
                or len(set(scales)) != len(scales)
                or any(type(x) is not int or x not in SCALES for x in scales)
            )
        ):
            raise ValueError(f"Block-causal cadences must be unique and selected from {SCALES}")
        for interval in (ms, *(scales or ())):
            acoustic_block_ms(stream, interval)
    elif "encoder_block_ms" in stream:
        raise ValueError("encoder_block_ms requires a block-causal encoder")
    elif scales is not None:
        raise ValueError("Training submission cadences require a block-causal encoder")
    return ms * (rate // 1000)


def history_limits(history):
    """LLM conversation limits in source seconds and sequence positions."""
    window = float(history.get("max_seconds", 64))
    step = float(history.get("evict_seconds", 8))
    positions = history.get("max_tokens", 8192)
    if not math.isfinite(window) or not 0 < step <= window:
        raise ValueError("Expected 0 < evict_seconds <= max_seconds")
    if type(positions) is not int or positions < 1:
        raise ValueError("max_tokens must be a positive integer")
    return window, step, positions


def load_config(path, overrides=None):
    path = Path(path).expanduser().resolve()
    cfg = _read(path)
    if overrides:
        pairs = (
            overrides.items()
            if isinstance(overrides, dict)
            else (x.split("=", 1) for x in overrides)
        )
        for key, value in pairs:
            if isinstance(value, str):
                value = yaml.safe_load(value)
            node = cfg
            parts = key.split(".")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = value
    root = Path(cfg["experiment"]["workspace"]).expanduser().resolve()
    name = cfg["experiment"]["name"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in (".", ".."):
        raise ValueError("experiment.name must be a safe single directory name")

    def absolute(value):
        candidate = Path(value).expanduser()
        return str((candidate if candidate.is_absolute() else root / candidate).resolve())

    for section, keys in {
        "model": ["path", "base_path"],
        "data": ["train_source", "dev_source", "prepared_dir", "offline_prepared_dir"],
        "evaluation": ["source", "output_dir"],
        "latency": ["segments_path", "reference_xml"],
    }.items():
        for key in keys:
            if cfg.get(section, {}).get(key):
                cfg[section][key] = absolute(cfg[section][key])
    output = absolute(str(Path(cfg["experiment"].get("output_root", "exp")) / name))
    cfg["experiment"]["output_dir"] = output
    cfg.update(_workspace=str(root), _config_path=str(path), _output_dir=output)
    if cfg["task"].get("type") != "streaming_s2tt" or cfg["task"].get(
        "include_transcript_in_input"
    ):
        raise ValueError(
            "Streaming input must contain audio and past predictions, never source transcripts"
        )
    stream = cfg["streaming"]
    submission_hop(cfg)
    if stream["eot_token_id"] != cfg["task"]["train_eos_token_id"]:
        raise ValueError("Decoder EOT and prompt EOT differ")
    history_limits(stream.get("history", {}))
    stream["chunk_seconds"] = stream["submit_ms"] / 1000
    return cfg
