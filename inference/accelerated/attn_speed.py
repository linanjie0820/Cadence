"""Exact-shape CUDA graphs for the frozen Qwen3-Omni Thinker, one stream only.

The first graph covers input norm, LoRA projections, QK norm and MRoPE.
The second covers output projection, residual add and post-attention norm.
Leave cache handling, the HF flash-attention call and the routed MLP eager.
Do not share CUDA graph buffers between layers, lengths, or decoders.

Use install(model, 'graph') ONCE in each worker after loading frozen weights,
outside the timed decode. install(model, 'none') restores original forwards.
Startup validates graph output bits and repeated cache appends before any
patch is installed. A failed startup must reject this candidate. Preflight
does not replace comparison with the complete reference decoding traces.
"""

import os
import threading
import time

import torch
from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as hf


BF = torch.bfloat16
GIB = 1024**3


def _exact(ref, got, label):
    if ref.shape != got.shape or ref.dtype != BF or got.dtype != BF:
        raise ValueError(f"{label}: shape or dtype changed")
    # Include the sign bit of zero in this check. Never accept matching NaNs.
    if not torch.equal(ref.contiguous().view(torch.int16), got.contiguous().view(torch.int16)):
        raise RuntimeError(f"{label}: CUDA graph is not bit-exact")
    if not torch.isfinite(got).all():
        raise RuntimeError(f"{label}: nonfinite CUDA graph output")


def _project(layer, x, cos, sin):
    a = layer.self_attn
    h = layer.input_layernorm(x)
    shape = (*h.shape[:-1], -1, a.head_dim)
    q = a.q_norm(a.q_proj(h).view(shape)).transpose(1, 2)
    k = a.k_norm(a.k_proj(h).view(shape)).transpose(1, 2)
    v = a.v_proj(h).view(shape).transpose(1, 2)
    q, k = hf.apply_rotary_pos_emb(q, k, cos, sin)
    return q, k, v


def _output(layer, x, y):
    residual = x + layer.self_attn.o_proj(y)
    return residual, layer.post_attention_layernorm(residual)


def _capture(fn, *args):
    # Caller holds a warmed, non-default stream. Each capture has its own
    # allocator pool because subsequent calls need not have the same order.
    torch.cuda.current_stream().synchronize()
    g = torch.cuda.CUDAGraph()
    g.capture_begin()
    try:
        out = fn(*args)
    finally:
        g.capture_end()
    return g, out


class _Pair:
    def __init__(self, layer, x, cos, sin):
        self.x = x.clone()
        self.cos = cos.clone()
        self.sin = sin.clone()
        a = layer.self_attn
        width = a.config.num_attention_heads * a.head_dim
        self.y = x.new_empty((1, x.size(1), width))
        pre = (layer, self.x, self.cos, self.sin)
        post = (layer, self.x, self.y)
        for _ in range(2):
            q, _, _ = _project(*pre)
            self.y.copy_(q.transpose(1, 2).reshape_as(self.y))
            _output(*post)
        self.pre, self.qkv = _capture(_project, *pre)
        self.post, self.res_norm = _capture(_output, *post)

    def project(self, x, cos, sin):
        self.x.copy_(x)
        self.cos.copy_(cos)
        self.sin.copy_(sin)
        self.pre.replay()
        return self.qkv

    def output(self, y):
        self.y.copy_(y)
        self.post.replay()
        return self.res_norm

    def check(self, layer, x, cos, sin):
        # The test values differ from capture, including the rotary positions.
        ref = _project(layer, x, cos, sin)
        got = self.project(x, cos, sin)
        y = ref[0].transpose(1, 2).reshape_as(self.y).contiguous()
        ref += _output(layer, x, y)
        got += self.output(y)
        for label, r, t in zip(("q", "k", "v", "residual", "normalized"), ref, got, strict=True):
            _exact(r, t, (layer.self_attn.layer_idx, x.size(1), label))


def _run(layer, pair, h, pos, mask, ids, cache, ix, kwargs):
    a = layer.self_attn
    cos, sin = pos
    q, k, v = pair.project(h, cos, sin)
    if cache is not None:
        # An append must never give the live cache aliases into a graph's
        # reusable output. Also true when a branch is cropped to length 0.
        opts = {"sin": sin, "cos": cos, "cache_position": ix}
        k, v = cache.update(k.clone(), v.clone(), a.layer_idx, opts)
    interface = hf.ALL_ATTENTION_FUNCTIONS[a.config._attn_implementation]
    y, _ = interface(
        a,
        q,
        k,
        v,
        mask,
        dropout=0.0,
        scaling=a.scaling,
        sliding_window=a.sliding_window,
        position_ids=ids,
        **kwargs,
    )
    y = y.reshape(*h.shape[:-1], -1).contiguous()
    residual, norm = pair.output(y)
    z = layer.mlp(norm)
    # Final add allocates fresh storage. No graph-owned tensor escapes.
    return residual + (z[0] if isinstance(z, tuple) else z)


def _inputs(net, length, offset):
    dev = net.embed_tokens.weight.device
    ix = torch.arange(offset, offset + length, device=dev)
    ids = ix.view(1, -1)
    h = net.embed_tokens((ids * 149 + 53) % net.embed_tokens.num_embeddings)
    pos = net.rotary_emb(h, ids[None].expand(3, 1, -1))
    return h, pos, ids, ix


def _check_cache(net, pairs):
    # Independent caches, with repeated replay at identical shape and
    # different positions. Include a branch rollback to exercise cropped KV.
    layer = net.layers[0]
    old = hf.DynamicCache(config=net.config)
    new = hf.DynamicCache(config=net.config)
    start = 0
    for step, n in enumerate((max(pairs), min(pairs), min(pairs), max(pairs))):
        if step == 3:
            start -= min(pairs)
            old.crop(start)
            new.crop(start)
        h, pos, ids, ix = _inputs(net, n, start)
        ref = layer(
            h,
            position_embeddings=pos,
            attention_mask=None,
            position_ids=ids,
            past_key_values=old,
            cache_position=ix,
        )
        got = _run(layer, pairs[n], h, pos, None, ids, new, ix, {})
        _exact(ref, got, ("attention+mlp", step))
        _exact(old.layers[0].keys, new.layers[0].keys, ("keys", step))
        _exact(old.layers[0].values, new.layers[0].values, ("values", step))
        start += n


def _wrapper(layer, pairs, owner, counts):
    original = layer.forward
    device, thread, stream = owner

    def forward(
        hidden_states,
        position_embeddings,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        cache_position=None,
        **kwargs,
    ):
        h = hidden_states
        pair = pairs.get(h.size(1))
        if (
            pair is None
            or h.size(0) != 1
            or h.dtype != BF
            or h.device != device
            or layer.training
            or torch.is_grad_enabled()
            or not torch.is_autocast_enabled("cuda")
            or torch.get_autocast_dtype("cuda") != BF
            or threading.get_ident() != thread
            or torch.cuda.current_stream(device).cuda_stream != stream
            or "past_key_value" in kwargs
            or any(x.dtype != BF or x.shape != pair.cos.shape for x in position_embeddings)
        ):
            counts["fallback_layers"] += 1
            return original(
                h,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                **kwargs,
            )
        counts["graph_layers"] += 1
        return _run(
            layer,
            pair,
            h,
            position_embeddings,
            attention_mask,
            position_ids,
            past_key_values,
            cache_position,
            kwargs,
        )

    return forward


def install(model, kind):
    """Returns JSON-safe installation checks and live layer counters."""
    if kind not in ("none", "graph"):
        raise ValueError(kind)
    net = model.base.thinker.model
    if hasattr(net, "_omni_graph_restore"):
        for layer, prev in zip(net.layers, net._omni_graph_restore, strict=True):
            if prev is None:
                del layer.forward
            else:
                layer.forward = prev
        del net._omni_graph_restore
    if kind == "none":
        return {"kind": kind}
    start = time.monotonic()
    device = net.embed_tokens.weight.device
    if (
        device.type != "cuda"
        or torch.cuda.current_device() != device.index
        or net.training
        or net.embed_tokens.weight.dtype != BF
        or net.config._attn_implementation != "flash_attention_2"
        or any(
            not isinstance(l, hf.Qwen3OmniMoeThinkerTextDecoderLayer)
            or l.training
            or l.self_attn.training
            or l.self_attn.sliding_window is not None
            for l in net.layers
        )
    ):
        raise ValueError(
            "Expected frozen BF16 Omni Thinker on the current CUDA device, flash_attention_2"
        )
    sizes = tuple(
        dict.fromkeys(map(int, os.getenv("OMNI_ATTN_LENGTHS", "1,6,5,9,10,14,15").split(",")))
    )
    if not sizes or min(sizes) < 1 or max(sizes) > 64 or len(sizes) > 24:
        raise ValueError("Expected 1..24 lengths of at most 64 tokens")
    stream = torch.cuda.current_stream(device)
    side = torch.cuda.Stream(device=device)
    owner = device, threading.get_ident(), stream.cuda_stream
    banks = [{} for _ in net.layers]
    stats = dict(kind=kind, graph_layers=0, fallback_layers=0, lengths=[])
    free = torch.cuda.mem_get_info(device)[0]
    side.wait_stream(stream)
    # Ordinary, long-lived graph inputs must be writable both inside and
    # outside inference_mode. No gradients, optimizer state, sampling or RNG.
    with (
        torch.inference_mode(False),
        torch.no_grad(),
        torch.cuda.stream(side),
        torch.autocast("cuda", dtype=BF, cache_enabled=False),
    ):
        for length in sizes:
            available = torch.cuda.mem_get_info(device)[0]
            if available < 6 * GIB or free - available > 8 * GIB:
                break
            x, (cos, sin), _, _ = _inputs(net, length, 8)
            u, (c, s), _, _ = _inputs(net, length, 503)
            for layer, bank in zip(net.layers, banks, strict=True):
                pair = _Pair(layer, x, cos, sin)
                pair.check(layer, u, c, s)
                bank[length] = pair
            stats["lengths"].append(length)
        if not stats["lengths"]:
            raise RuntimeError("Insufficient memory to capture the first attention graph")
    side.synchronize()
    with torch.inference_mode(False), torch.no_grad(), torch.autocast("cuda", dtype=BF):
        _check_cache(net, banks[0])
    stream.synchronize()
    stats.update(
        checked_pairs=len(net.layers) * len(stats["lengths"]),
        free_delta_mib=(free - torch.cuda.mem_get_info(device)[0]) // 2**20,
        prepare_seconds=time.monotonic() - start,
    )
    replacements = [_wrapper(l, b, owner, stats) for l, b in zip(net.layers, banks, strict=True)]
    net._omni_graph_restore = [l.__dict__.get("forward") for l in net.layers]
    for layer, forward in zip(net.layers, replacements, strict=True):
        layer.forward = forward
    return stats
