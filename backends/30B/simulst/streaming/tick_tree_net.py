"""400 ms native SFT with isolated read/write branches for Qwen3-Omni.

Use the Thinker's text projections (including LoRA), interleaved MRoPE,
per-token expert routing and post-norm. The only custom attention operation
is the same additive tree mask used by the ASR-500 reference implementation.
This path runs only during teacher forcing; decoding uses the native KV cache.
"""

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import apply_rotary_pos_emb

from .tick_tree_data import mask


def block(layer, x, cos, sin, bias):
    u = layer.input_layernorm(x)
    a = layer.self_attn
    if a.attention_dropout or a.sliding_window is not None:
        raise ValueError("The frozen recipe requires full attention and no dropout")
    shape = (*x.shape[:2], -1, a.head_dim)
    q = a.q_norm(a.q_proj(u).view(shape)).transpose(1, 2)
    k = a.k_norm(a.k_proj(u).view(shape)).transpose(1, 2)
    v = a.v_proj(u).view(shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    heads = q.size(1)
    groups = a.num_key_value_groups
    assert k.size(1) * groups == heads and v.shape == k.shape
    if groups != 1:
        # SDPA's memory-efficient backend in PyTorch 2.6 expects equal counts.
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    assert v.dtype == bias.dtype == x.dtype
    # Use one broadcast bias per example. Expanding it into a contiguous
    # [batch, heads, length, length] tensor can cost several GiB per layer.
    backend = SDPBackend.EFFICIENT_ATTENTION if x.is_cuda else SDPBackend.MATH
    with sdpa_kernel(backend):
        y = F.scaled_dot_product_attention(
            q.to(v.dtype),
            k.to(v.dtype),
            v,
            attn_mask=bias.expand(-1, heads, -1, -1),
            is_causal=False,
            scale=a.scaling,
            dropout_p=0.0,
        )
    h = x + a.o_proj(y.transpose(1, 2).reshape(*x.shape[:2], -1).contiguous())
    routed = layer.mlp(layer.post_attention_layernorm(h))
    # Native and packed Omni sparse blocks return (states, router_logits).
    # Keep the router in the differentiable activation path. No extra
    # load-balancing loss is added to the reference lexical/action objective.
    if isinstance(routed, tuple):
        routed = routed[0]
    return h + routed


def compute(net, x, c, b, n=None, recompute=True):
    """Evaluate the causal spine and every isolated branch in a single pass."""
    if x.ndim != 3 or x.shape[:2] != c.shape or b.shape != c.shape:
        raise ValueError("Packed token and branch dimensions differ")
    if x.is_cuda and (x.dtype != torch.bfloat16 or x.size(1) % 16):
        raise ValueError("Expected BF16 tree inputs padded to a multiple of 16")
    bias, positions = mask(c, b, x.dtype)
    # Branch positions start from their actual attachment point in the
    # spine, applying the same index to each of the three speech RoPE axes.
    cos, sin = net.rotary_emb(x, positions)
    layers = net.layers if n is None else net.layers[:n]
    for layer in layers:
        if recompute and torch.is_grad_enabled():
            # The acoustic and token embeddings are frozen. A reentrant
            # checkpoint would silently drop gradients on the first adapters.
            x = checkpoint(
                block,
                layer,
                x,
                cos,
                sin,
                bias,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            x = block(layer, x, cos, sin, bias)
    return net.norm(x)
