"""A small fixed projection of the most recent 400 ms acoustic vectors.
Input is strictly one encoder delivery, never a revised or future view.
"""

import torch


def pool(x):
    # identical for training and step-wise deployment
    assert x.ndim == 2 and x.shape[-1] == 2048 and 0 < len(x) <= 6
    y = x.float()
    m = y.mean(0)
    return torch.cat((m, (y - m).square().mean(0).sqrt()))


def net(width):
    from torch import nn

    if not width:
        return nn.Linear(4096, 1)
    return nn.Sequential(nn.Linear(4096, width), nn.SiLU(), nn.Linear(width, 1))


def restore(path, device):
    from pathlib import Path

    if Path(path).suffix == ".safetensors":
        from safetensors.torch import load_file

        tensors = load_file(str(path), device="cpu")
        z = dict(m=tensors.pop("m"), g=tensors.pop("g"), width=24, params=tensors)
    else:
        z = torch.load(path, weights_only=True, map_location="cpu")
    head = net(z["width"])
    head.load_state_dict(z["params"])
    head.requires_grad_(False)
    head.eval()
    head.to(device)
    m = z["m"].to(device)
    g = z["g"].to(device)

    def score(x):
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            return head(((x.float() - m) * g).clamp_(-6.0, 6.0)).squeeze(-1).sigmoid()

    return score


class BlockVAD:
    """Optional FireRed Stream-VAD reference adapter. Feed one delivered mono block at a time."""

    def __init__(self, model_dir):
        from fireredvad.stream_vad import FireRedStreamVad

        self.v = FireRedStreamVad.from_pretrained(str(model_dir))
        self.v.vad_model.eval()
        self.reset()

    def reset(self):
        self.v.reset()

    def detect(self, pcm):
        import numpy as np
        import torch

        x = np.asarray(pcm)
        if x.ndim != 1 or not 0 < len(x) <= 6400:
            raise ValueError("one delivered mono block, 16 kHz, <= 6400 samples")
        if x.dtype != np.int16:
            if not np.issubdtype(x.dtype, np.floating):
                raise ValueError("Use int16 or normalized float PCM")
            x = np.clip(x.astype(np.float32) * 32768, -32768, 32767).astype("int16")
        if len(x) < 400:
            return False
        with torch.no_grad():
            feat, _ = self.v.audio_feat.extract(x)
            prob, self.v.model_caches = self.v.vad_model.forward(
                feat.unsqueeze(0), caches=self.v.model_caches
            )
            return int((prob.flatten() >= 0.5).sum()) >= 8
