"""Packed prefix-tree forward. No parameter or text-model change at deployment.
Only training-time attention changes. Primary loss has the same exact target
denominator as 2s label SFT. Auxiliary weights are specified relative to it.
"""

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.nn.attention import sdpa_kernel, SDPBackend
from .tick_tree_data import mask


def block(layer, x, cos, sin, bias):
    from qwen_asr.core.transformers_backend.modeling_qwen3_asr import apply_rotary_pos_emb

    u = layer.input_layernorm(x)
    a = layer.self_attn
    assert not a.attention_dropout and a.head_dim == 128
    shape = (*x.shape[:2], -1, a.head_dim)
    q = a.q_norm(a.q_proj(u).view(shape)).transpose(1, 2)
    k = a.k_norm(a.k_proj(u).view(shape)).transpose(1, 2)
    v = a.v_proj(u).view(shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    q = q.to(v.dtype)
    k = k.to(v.dtype)
    heads = q.shape[1]
    assert heads % k.shape[1] == 0
    k = k.repeat_interleave(heads // k.shape[1], dim=1)
    v = v.repeat_interleave(heads // v.shape[1], dim=1)
    assert v.dtype == bias.dtype == torch.bfloat16
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias.expand(-1, heads, -1, -1),
            is_causal=False,
            scale=a.scaling,
            dropout_p=0.0,
        )
    h = x + a.o_proj(y.transpose(1, 2).reshape(*x.shape[:2], -1))
    return h + layer.mlp(layer.post_attention_layernorm(h))


def compute(net, x, c, b, n=None, recompute=True):
    bias, p = mask(c, b, torch.bfloat16)
    cos, sin = net.rotary_emb(x, p)
    for layer in net.layers[:n]:
        if recompute and torch.is_grad_enabled():
            x = checkpoint(
                block, layer, x, cos, sin, bias, use_reentrant=False, preserve_rng_state=False
            )
        else:
            x = block(layer, x, cos, sin, bias)
    return net.norm(x)
