"""Frozen Qwen audio tower with bidirectional blocks and up to eight seconds of local attention."""

from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from .acoustic import RollingLogMel
from .prepare import HISTORY, RATE, vectors

BLOCK = 6400


def history_blocks(block, current_samples):
    """Completed whole blocks that fit alongside the current (possibly short) block."""
    return (HISTORY - current_samples) // block


class BlockFrontend:
    """Finalize each CNN position once, on the native one-second convolution grid."""

    def __init__(self, offline, block=BLOCK):
        self.block = block
        self.tower = offline.base.thinker.audio_tower
        self.spectrum = RollingLogMel(offline.processor.feature_extractor)
        self.wave = np.empty(0, dtype=np.float32)
        self.end = 0

    def push(self, wave):
        if wave.ndim != 1 or not 0 < len(wave) <= self.block or self.end % self.block:
            raise ValueError("Expected one full acoustic block or the final short block")
        prev = self.end
        self.end += len(wave)
        width_samples = history_blocks(self.block, len(wave)) * self.block + len(wave)
        self.wave = np.concatenate((self.wave, wave))[-width_samples:]
        start = self.end - len(self.wave)
        fresh = vectors(self.end) - vectors(prev)
        tower = self.tower
        if not fresh:
            return tower.conv_out.weight.new_empty((0, tower.conv_out.out_features))
        # Same waveform, window normalization and CNN phase as the rolling baseline.
        # Discard all but the native one-second CNN groups touched by this update.
        mel, _ = self.spectrum.make_mel(self.wave, start)
        width = min(100, mel.shape[-1])
        group = prev // RATE - start // RATE
        parts = mel[:, 100 * group :].T.split(100)
        x = torch.stack([F.pad(p, (0, 0, 0, width - len(p))) for p in parts])
        x = x.transpose(1, 2).unsqueeze(1).to(tower.conv2d1.weight)
        x = F.gelu(tower.conv2d3(F.gelu(tower.conv2d2(F.gelu(tower.conv2d1(x))))))
        batch, channels, freq, steps = x.shape
        x = tower.conv_out(x.permute(0, 3, 1, 2).reshape(batch, steps, channels * freq))
        x = x + tower.positional_embedding.positional_embedding[:steps].to(x)
        x = torch.cat([part[: (len(p) + 7) // 8] for part, p in zip(x, parts)])
        x = x[vectors(prev % RATE) :]
        if len(x) != fresh:
            raise ValueError("Block frontend drifted off the Qwen convolution grid")
        return x


def attend(layer, x, history=None, mask=None):
    attn = layer.self_attn
    normalized = layer.self_attn_layer_norm(x)

    def heads(projection):
        return projection(normalized).view(len(x), attn.num_heads, attn.head_dim).transpose(0, 1)

    q, k, v = heads(attn.q_proj), heads(attn.k_proj), heads(attn.v_proj)
    if history is not None:
        history.append((k, v))
        k = torch.cat([pair[0] for pair in history], dim=1)
        v = torch.cat([pair[1] for pair in history], dim=1)
    z = F.scaled_dot_product_attention(
        q.unsqueeze(0),
        k.unsqueeze(0),
        v.unsqueeze(0),
        attn_mask=mask,
        dropout_p=0.0,
        scale=attn.scaling,
    )
    x = x + attn.out_proj(z[0].transpose(0, 1).reshape(len(x), -1))
    return x + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(x))))


def project_audio(tower, x):
    return tower.proj2(tower.act(tower.proj1(tower.ln_post(x))))


@torch.no_grad()
def masked_reference(offline, wave, block=BLOCK):
    """Independent full-sequence block-mask reference for numerical checks."""
    front = BlockFrontend(offline, block)
    pieces = [front.push(wave[i : i + block]) for i in range(0, len(wave), block)]
    x = torch.cat(pieces)
    groups = torch.repeat_interleave(
        torch.arange(len(pieces), device=x.device),
        torch.tensor([len(p) for p in pieces], device=x.device),
    )
    start = groups * block
    end = (start + block).clamp(max=len(wave))
    allowed = (groups[:, None] >= groups[None, :]) & (end[:, None] - start[None, :] <= HISTORY)
    for layer in front.tower.layers:
        x = attend(layer, x, mask=allowed)
    return project_audio(front.tower, x)


class CachedAudio:
    """Online session. A dialogue turn can contain one or several base blocks."""

    def __init__(self, offline, hop=BLOCK, block=BLOCK):
        if not 0 < block <= hop <= HISTORY or hop % block:
            raise ValueError("Unsupported block-causal submission interval")
        self.hop = hop
        self.block = block
        self.front = BlockFrontend(offline, block)
        self.history = [deque() for layer in self.front.tower.layers]

    @torch.no_grad()
    def push(self, wave):
        if not 0 < len(wave) <= self.hop or self.front.end % self.hop:
            raise ValueError("Expected a full submission or the final partial turn")
        out = []
        tower = self.front.tower
        for begin in range(0, len(wave), self.block):
            piece = wave[begin : begin + self.block]
            keep = history_blocks(self.block, len(piece))
            x = self.front.push(piece)
            if len(x):
                for layer, history in zip(tower.layers, self.history):
                    while len(history) > keep:
                        history.popleft()
                    x = attend(layer, x, history)
                out.append(project_audio(tower, x))
        if out:
            return torch.cat(out)
        return tower.proj2.weight.new_empty((0, tower.proj2.out_features))


@torch.no_grad()
def encode_recording(offline, wave, block=BLOCK):
    """Use the online BF16 kernel shapes in teacher forcing, at every submission scale."""
    state = CachedAudio(offline, block, block)
    return torch.cat([state.push(wave[i : i + block]) for i in range(0, len(wave), block)])
