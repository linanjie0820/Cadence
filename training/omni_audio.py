"""Extract the frozen Omni tower without loading the language model."""

from collections import defaultdict
import hashlib
import json
from types import SimpleNamespace

WIDTH = 2048
PREFIX = "thinker.audio_tower."


def read(path):
    return json.loads(path.read_bytes())


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_weights(BASE):
    """Read only 525 audio weights, checking their names and bytes."""
    from safetensors import safe_open
    import torch

    files = defaultdict(list)
    for key, part in read(BASE / "model.safetensors.index.json")["weight_map"].items():
        if key.startswith(PREFIX):
            files[part].append(key)
    state, checks = {}, {}
    for part, keys in sorted(files.items()):
        with safe_open(BASE / part, framework="pt", device="cpu") as sf:
            for key in keys:
                t = sf.get_tensor(key).contiguous()
                state[key[len(PREFIX) :]] = t
                checks[key] = hashlib.sha256(t.view(torch.uint8).numpy()).hexdigest()
    assert len(state) == 525
    return state, digest(checks)


def encoder(BASE, device):
    from simulst.streaming.prepare import vectors
    import torch
    from transformers import AutoProcessor, Qwen3OmniMoeConfig
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeAudioEncoder,
        _get_feat_extract_output_lengths,
    )
    from transformers.modeling_utils import no_init_weights

    cfg = Qwen3OmniMoeConfig.from_pretrained(
        str(BASE), local_files_only=True
    ).thinker_config.audio_config
    assert (cfg.d_model, cfg.encoder_attention_heads, cfg.output_dim) == (1280, 20, WIDTH)
    assert (cfg.n_window, cfg.n_window_infer) == (50, 800)
    proc = AutoProcessor.from_pretrained(str(BASE), local_files_only=True, fix_mistral_regex=True)
    assert proc.feature_extractor.sampling_rate == 16000
    frames = torch.arange(6401)
    assert _get_feat_extract_output_lengths(frames).tolist() == [
        vectors(i * 160) for i in range(6401)
    ]
    weights, _ = load_weights(BASE)
    with no_init_weights():
        tower = Qwen3OmniMoeAudioEncoder(cfg)
    tower.load_state_dict(weights, strict=True, assign=True)
    del weights
    tower.requires_grad_(False).eval().to(device=device, dtype=torch.bfloat16)
    assert tower.proj2.out_features == WIDTH and not tower.training
    return SimpleNamespace(
        base=SimpleNamespace(thinker=SimpleNamespace(audio_tower=tower)), processor=proc
    )
