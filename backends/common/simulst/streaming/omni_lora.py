"""Qwen3-Omni speech-to-text with frozen base weights and attention-only LoRA."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from types import MethodType

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from simulst.modeling.offline import OfflineSTModel, require_flash_attention

BACKEND = "qwen3_omni_lora"
WEIGHTS = "omni_lora.safetensors"
MANIFEST = "omni_lora.json"
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)


def base_source(model_dir):
    path = Path(model_dir).resolve()
    config = path / "config.json"
    index = path / "model.safetensors.index.json"
    if json.loads(config.read_text())["model_type"] != "qwen3_omni_moe":
        raise ValueError(f"Expected a Qwen3-Omni MoE checkpoint at {path}")
    shards = set(json.loads(index.read_text())["weight_map"].values())
    missing = [name for name in sorted(shards) if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Omni checkpoint shards: {missing}")
    return {
        "path": str(path),
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
    }


class LoRALinear(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.scale = alpha / rank
        factory = {"dtype": torch.float32, "device": linear.weight.device}
        self.lora_A = nn.Parameter(torch.empty(rank, linear.in_features, **factory))
        self.lora_B = nn.Parameter(torch.zeros(linear.out_features, rank, **factory))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base = self.linear(x)
        # Compute the small residual in FP32 even when the surrounding model uses BF16.
        with torch.autocast(x.device.type, enabled=False):
            update = nn.functional.linear(nn.functional.linear(x.float(), self.lora_A), self.lora_B)
        return base + (update * self.scale).to(base.dtype)


def _training_expert_forward(block, hidden_states):
    """Group routes once while retaining the native BF16 expert and accumulation order."""
    if not block.training:
        return type(block).forward(block, hidden_states)
    batch, seq, width = hidden_states.shape
    x = hidden_states.reshape(-1, width)
    router_logits = block.gate(x)
    probs, expert_ids = torch.topk(
        torch.softmax(router_logits, dim=1, dtype=torch.float32), block.top_k, dim=-1
    )
    if block.norm_topk_prob:
        probs = probs / probs.sum(dim=-1, keepdim=True)
    probs = probs.to(x.dtype)

    # The upstream where(mask[expert]) visits top-k slot first, then token index.
    # Stable sorting in that same order preserves each expert's input and accumulation order.
    sorted_ids, order = expert_ids.T.contiguous().flatten().sort(stable=True)
    stops = torch.searchsorted(
        sorted_ids, torch.arange(1, block.num_experts + 1, device=x.device)
    ).tolist()
    tokens = order.remainder(x.size(0))
    slots = torch.div(order, x.size(0), rounding_mode="floor")
    output = torch.zeros_like(x)
    start = 0
    for layer, stop in zip(block.experts, stops):
        if stop > start:
            rows = tokens[start:stop]
            weights = probs[rows, slots[start:stop], None]
            output.index_add_(0, rows, layer(x[rows]) * weights)
        start = stop
    return output.reshape(batch, seq, width), router_logits


def adapter_parameters(offline):
    return {
        name: p
        for name, p in offline.base.named_parameters()
        if name.endswith((".lora_A", ".lora_B"))
    }


def save_adapter(offline, directory):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    params = adapter_parameters(offline)
    if not params:
        raise ValueError("No Omni LoRA weights to save")
    tmp = path / (WEIGHTS + ".tmp")
    save_file({k: v.detach().cpu().contiguous() for k, v in params.items()}, str(tmp))
    tmp.replace(path / WEIGHTS)
    atomic_json(path / MANIFEST, offline.omni_adapter)


def portable_manifest(meta):
    # The absolute path is machine-specific. Keep model identity checks intact.
    return {**meta, "base": {k: v for k, v in meta["base"].items() if k != "path"}}


def restore_adapter(offline, directory):
    path = Path(directory)
    if portable_manifest(json.loads((path / MANIFEST).read_text())) != offline.omni_adapter:
        raise ValueError(f"Incompatible Omni base or adapter in {path}")
    target = adapter_parameters(offline)
    saved = load_file(str(path / WEIGHTS))
    if set(saved) != set(target) or any(
        w.shape != target[k].shape or w.dtype != target[k].dtype for k, w in saved.items()
    ):
        raise ValueError(f"LoRA tensor set, shape or dtype mismatch in {path}")
    with torch.no_grad():
        for k, w in saved.items():
            target[k].copy_(w)


def load_omni(cfg, device, for_training):
    from transformers import AutoProcessor, Qwen3OmniMoeConfig, Qwen3OmniMoeForConditionalGeneration

    deterministic = cfg["runtime"].get("flash_attention_deterministic")
    if isinstance(deterministic, bool):
        os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1" if deterministic else "0"
    require_flash_attention()
    model_cfg = cfg["model"]
    if set(model_cfg["attention"][k] for k in ("audio_backend", "llm_backend")) != {
        "flash_attention_2"
    }:
        raise ValueError("Omni streaming requires FlashAttention 2")
    if (
        cfg["runtime"]["frozen_audio_dtype"] != "bfloat16"
        or cfg["runtime"]["trainable_master_dtype"] != "float32"
    ):
        raise ValueError("Expected BF16 frozen weights and FP32 LoRA weights")
    requested = Path(model_cfg["path"])
    archived = requested / MANIFEST
    if archived.is_file():
        manifest = json.loads(archived.read_text())
        if not model_cfg.get("base_path"):
            raise ValueError("Set model.base_path to the local Qwen3-Omni backbone directory")
        source = base_source(model_cfg["base_path"])
        options = manifest["lora"]
    else:
        source = base_source(requested)
        options = model_cfg["lora"]
    rank, alpha = options["rank"], options["alpha"]
    if type(rank) is not int or rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    targets = tuple(options["target_modules"])
    if not targets or len(set(targets)) != len(targets) or not set(targets).issubset(PROJECTIONS):
        raise ValueError(f"Choose distinct LoRA targets from {PROJECTIONS}")
    meta = {"format": 1, "backend": BACKEND, "base": source, "lora": options}
    meta = portable_manifest(meta)
    if archived.is_file() and portable_manifest(manifest) != meta:
        raise ValueError("The original Omni base differs from the adapter manifest")
    path = source["path"]
    proc = AutoProcessor.from_pretrained(
        path, local_files_only=True, fix_mistral_regex=model_cfg.get("fix_mistral_regex", True)
    )
    config = Qwen3OmniMoeConfig.from_pretrained(path, local_files_only=True)
    from .tick_pulse import AUDIO, START, AUDIO_END, WRITE, READ

    markers = (START, AUDIO, AUDIO_END, WRITE, READ)
    actual = (
        config.thinker_config.audio_start_token_id,
        config.thinker_config.audio_token_id,
        proc.tokenizer.convert_tokens_to_ids(
            getattr(
                proc, "audio_eos_token", getattr(proc.tokenizer, "audio_eos_token", "<|audio_end|>")
            )
        ),
        proc.tokenizer.convert_tokens_to_ids("<|im_start|>"),
        proc.tokenizer.convert_tokens_to_ids("<|im_end|>"),
    )
    if markers != actual or config.thinker_config.text_config.hidden_size != 2048:
        raise ValueError(f"Incompatible Qwen3-Omni markers/width: {actual} vs {markers}")
    from .protocol import StreamProtocol
    from .tick_pulse import delimiters

    for language in ("en", "zh"):
        delimiters(StreamProtocol(proc, cfg, source=language))
    config.enable_audio_output = False

    class AudioTextOmni(Qwen3OmniMoeForConditionalGeneration):
        _keys_to_ignore_on_load_unexpected = [r"^talker\.", r"^code2wav\.", r"^thinker\.visual\."]

        def __init__(self, config):
            super().__init__(config)
            del self.thinker.visual

    base, info = AudioTextOmni.from_pretrained(
        path,
        config=config,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map={"": device},
        output_loading_info=True,
    )
    if any(
        info.get(k) for k in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs")
    ):
        raise RuntimeError(f"Incompatible Omni speech/text weights in {path}: {str(info)[:1000]}")
    if base.thinker.lm_head.weight is base.thinker.get_input_embeddings().weight:
        raise ValueError("The original Omni embedding and output head must remain untied")
    attention = model_cfg["attention"]
    tower = base.thinker.audio_tower
    if (tower.n_window, tower.n_window_infer) != (
        attention["n_window"],
        attention["n_window_infer"],
    ):
        raise ValueError("Unexpected Omni audio window")
    # Independent-test YAMLs may have been written for a full-model export.
    cfg = {
        **cfg,
        "model": {
            **model_cfg,
            "freeze_prefixes": ["thinker."],
            "train_prefixes": [],
            "preserve_tied_embeddings": False,
        },
    }
    offline = OfflineSTModel(base, proc, cfg, for_training=for_training)
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeThinkerTextSparseMoeBlock,
    )

    backend = cfg["runtime"].get("omni_expert_backend", "sorted")
    if backend not in ("sorted", "packed"):
        raise ValueError(f"Unsupported Omni expert backend: {backend}")
    expert_forward = _training_expert_forward
    if for_training and backend == "packed":
        from .omni_packed import packed_expert_forward

        expert_forward = packed_expert_forward
    use_training_routing = for_training and os.environ.get("SIMULST_OMNI_NATIVE_ROUTING") != "1"
    for layer in base.thinker.model.layers:
        if use_training_routing and isinstance(layer.mlp, Qwen3OmniMoeThinkerTextSparseMoeBlock):
            layer.mlp.forward = MethodType(expert_forward, layer.mlp)
        for name in targets:
            attention_layer = layer.self_attn
            adapted = LoRALinear(getattr(attention_layer, name), rank, alpha)
            adapted.lora_A.requires_grad_(for_training)
            adapted.lora_B.requires_grad_(for_training)
            setattr(attention_layer, name, adapted)
    offline.omni_adapter = meta
    if archived.is_file():
        for name in ("decision.safetensors", "decision.json"):
            if not (requested / name).is_file():
                raise FileNotFoundError(requested / name)
        restore_adapter(offline, requested)
    offline.train(for_training)
    return offline
