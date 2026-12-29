"""Configuration with explicit workspace-relative path resolution."""

import copy
import re
from pathlib import Path
import yaml


def validate_training_prefixes(cfg):
    model = cfg["model"]
    if model.get("backend") == "qwen3_omni_lora" and cfg["task"]["type"] == "streaming_s2tt":
        if model["freeze_prefixes"] != ["thinker."] or model["train_prefixes"]:
            raise ValueError("Omni LoRA must freeze every original Thinker parameter")
    elif model["freeze_prefixes"] != ["thinker.audio_tower."] or set(model["train_prefixes"]) != {
        "thinker.model.",
        "thinker.lm_head.",
    }:
        raise ValueError("Freeze the audio tower and train the text model and output head")


def load_config(path, overrides=None):
    path = Path(path).expanduser().resolve()
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a mapping")
    cfg = copy.deepcopy(cfg)
    if overrides:
        items = (
            overrides.items()
            if isinstance(overrides, dict)
            else (s.split("=", 1) for s in overrides)
        )
        for key, value in items:
            if isinstance(value, str):
                value = yaml.safe_load(value)
            node = cfg
            parts = key.split(".")
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = value
    root = Path(cfg["experiment"]["workspace"]).expanduser().resolve()
    name = cfg["experiment"]["name"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in (".", ".."):
        raise ValueError("experiment.name must be a single safe directory name")

    def absolute(value):
        p = Path(value).expanduser()
        return str((p if p.is_absolute() else root / p).resolve())

    for section, key in [
        ("model", "path"),
        ("data", "train_source"),
        ("data", "prepared_dir"),
    ]:
        value = cfg[section][key]
        if key in {"train_source", "dev_source"} and isinstance(value, dict):
            if set(value) != {"en2zh", "zh2en"}:
                raise ValueError(f"{key} must specify both en2zh and zh2en manifests")
            cfg[section][key] = {d: absolute(v) for d, v in value.items()}
        else:
            cfg[section][key] = absolute(value)
    cfg["experiment"]["output_dir"] = absolute(
        str(Path(cfg["experiment"].get("output_root", "exp")) / name)
    )
    cfg["_workspace"] = str(root)
    cfg["_config_path"] = str(path)
    cfg["_output_dir"] = cfg["experiment"]["output_dir"]
    expected = (
        cfg["runtime"]["world_size"]
        * cfg["training"]["micro_batch_size_per_gpu"]
        * cfg["training"]["gradient_accumulation_steps"]
    )
    if expected != cfg["training"]["expected_global_batch_size"]:
        raise ValueError("Global batch configuration does not agree")
    validate_training_prefixes(cfg)
    if cfg["task"].get("include_transcript_in_input") or (
        cfg["task"].get("include_streaming_steps") and cfg["task"].get("type") != "streaming_s2tt"
    ):
        raise ValueError(
            "Offline translation input must not contain labels or streaming trajectories"
        )
    return cfg
