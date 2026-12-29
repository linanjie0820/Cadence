"""Exact-shape inference dispatch for the frozen Qwen3-Omni Thinker.

No model files or classes are changed. check() compares both outputs of
every expert block to the native implementation, without switching modes.
install() changes only the supplied inference instance. Use 'native' to undo.
"""

from __future__ import annotations

import time
from types import MethodType

import torch
from torch.nn import functional as F


def _routes(block, x):
    # Preserve the HF router, including the original top-k tie resolution.
    logits = block.gate(x)
    p = F.softmax(logits, dim=1, dtype=torch.float)
    p, ids = torch.topk(p, block.top_k, dim=-1)
    if block.norm_topk_prob:
        p /= p.sum(dim=-1, keepdim=True)
    return logits, p.to(x.dtype), ids


def _layout(ids, limits):
    # Native where(mask[expert]) traverses slot, then token. A stable
    # sort reproduces this order within each expert, including repeated rows.
    tokens, k = ids.shape
    ordered, idx = ids.T.contiguous().view(-1).sort(stable=True)
    ends = torch.searchsorted(ordered, limits)
    return idx, ends, tokens, k


def _destinations(idx, tokens, k):
    # Each token has at most one route to a given expert. Inverse indices
    # sorted within each token therefore match ascending expert ID, exactly
    # the order used by HF's successive BF16 index_add_ calls.
    inv = torch.empty_like(idx)
    inv.scatter_(0, idx, torch.arange(idx.numel(), device=idx.device))
    return inv.view(k, tokens).T.sort(dim=1).values.int().contiguous()


def _guard(block, hidden):
    if block.training or torch.is_grad_enabled():
        raise RuntimeError("Expert dispatch is for eval() with no_grad/inference_mode only")
    if hidden.ndim != 3 or hidden.dtype != torch.bfloat16:
        raise ValueError(f"Expected BF16 B,T,H, got {hidden.dtype} {hidden.shape}")


def _sorted(block, hidden_states):
    """Fallback retaining native expert modules and the native index_add_."""
    _guard(block, hidden_states)
    x = hidden_states.view(-1, hidden_states.shape[-1])
    logits, p, ids = _routes(block, x)
    idx, ends, tokens, _ = _layout(ids, block._speed_limits)
    rows = idx.remainder(tokens)
    weights = p.T.contiguous().view(-1, 1).index_select(0, idx)
    out = torch.zeros_like(x)
    start = 0
    for expert, stop in zip(block.experts, ends.tolist(), strict=True):
        if start < stop:
            sel = rows[start:stop]
            value = expert(x.index_select(0, sel)) * weights[start:stop]
            out.index_add_(0, sel, value.to(x.dtype))
        start = stop
    return out.view_as(hidden_states), logits


def _packed(block, hidden_states):
    """Issue each active expert's exact native BF16 mm shape from C++."""
    _guard(block, hidden_states)
    x = hidden_states.view(-1, hidden_states.shape[-1])
    logits, p, ids = _routes(block, x)
    idx, ends, tokens, k = _layout(ids, block._speed_limits)
    weights = p.T.contiguous().view(-1, 1).index_select(0, idx)
    if tokens == 1:
        # One distinct expert per route. Every input row is identical and
        # sorted expert order already is merge order, so no inverse needed.
        routed = x.expand(k, -1).contiguous()
        positions = block._speed_single
    else:
        routed = x.index_select(0, idx.remainder(tokens))
        positions = _destinations(idx, tokens, k)
    # One host transfer per block, not one per active expert. The C++
    # extension accesses the existing frozen weights without copying them.
    splits = ends.tolist()
    gate, up, down = block._speed_groups
    mid = F.silu(gate.project(routed, splits, False)) * up.project(routed, splits, False)
    values = down.project(mid, splits, False)
    # Keep multiplication and reduction separate so the routing product
    # rounds to BF16 before each addition, and retain sequential rounding.
    merged = block._speed_sum(values * weights, positions, False)
    return merged.view_as(hidden_states), logits


_KINDS = {"native": None, "sorted": _sorted, "packed": _packed}


def _blocks(model, kind):
    if kind not in _KINDS:
        raise ValueError(kind)
    if model.base.training:
        raise RuntimeError("Model must already be in eval mode")
    blocks = [layer.mlp for layer in model.base.thinker.model.layers]
    if len(blocks) != 48:
        raise ValueError("Expected the 48-layer Omni Thinker")
    for block in blocks:
        if (
            type(block).__name__ != "Qwen3OmniMoeThinkerTextSparseMoeBlock"
            or (block.num_experts, block.top_k, len(block.experts)) != (128, 8, 128)
            or block.training
            or block.gate.weight.dtype != torch.bfloat16
            or not block.gate.weight.is_cuda
        ):
            raise ValueError("Unsupported expert layout or dtype")
        override = block.__dict__.get("forward")
        if override is not None and getattr(override, "__func__", None) not in (_packed, _sorted):
            raise RuntimeError("Refusing to replace another forward hook")
    return blocks


def _prepare(blocks, kind):
    if kind == "native":
        return
    device = blocks[0].gate.weight.device
    limits = torch.arange(1, blocks[0].num_experts + 1, device=device)
    single = torch.arange(blocks[0].top_k, device=device, dtype=torch.int32)[None, :]
    if kind == "packed":
        from simulst.streaming.omni_packed import _projection_groups, _sum_routes
    for block in blocks:
        if block.gate.weight.device != device:
            raise ValueError("Expected a single-device Thinker")
        block._speed_limits = limits
        if kind == "packed":
            if block.experts[0].config.hidden_act != "silu":
                raise ValueError("Only the native SiLU experts are supported")
            block._speed_single = single
            block._speed_groups = _projection_groups(block)
            block._speed_sum = _sum_routes


def install(model, kind):
    """Prepare the whole stack before changing any forward dispatch."""
    blocks = _blocks(model, kind)
    _prepare(blocks, kind)
    for block in blocks:
        if kind == "native":
            block.__dict__.pop("forward", None)
        else:
            block.forward = MethodType(_KINDS[kind], block)
    return {"kind": kind, "layers": len(blocks)}


def _equal(reference, actual, where):
    for name, expected, got in zip(("hidden", "router"), reference, actual, strict=True):
        if (
            got.shape != expected.shape
            or got.dtype != expected.dtype
            or got.device != expected.device
            or not torch.isfinite(got).all()
        ):
            raise AssertionError(f"{where}: invalid {name} output")
        # Compare representations, including the sign bit of zero.
        a = expected.contiguous().view(torch.uint8)
        b = got.contiguous().view(torch.uint8)
        if not torch.equal(a, b):
            delta = (expected.float() - got.float()).abs().max().item()
            raise AssertionError(
                f"{where}: {name} differs in {(a != b).sum().item()} bytes, max_abs={delta}"
            )


@torch.inference_mode()
def check(model, kind):
    """Warm up the implementation and measure dispatch, without an RNG side effect.

    Times are milliseconds for all 48 isolated expert layers per length.
    They exclude attention, speech processing, and the rest of decoding.
    """
    blocks = _blocks(model, kind)
    _prepare(blocks, kind)
    device = blocks[0].gate.weight.device
    width = blocks[0].gate.in_features
    gen = torch.Generator(device=device).manual_seed(1221042)
    native = type(blocks[0]).forward
    candidate = _KINDS[kind] or native
    result = dict(kind=kind, layers=len(blocks), comparisons=0, ms={}, exact=True)
    with torch.cuda.device(device):
        for length in (1, 5, 6, 17, 63, 1024):
            # 1 is lexical, 5/6 a 400ms query, 17/63 include prior blocks.
            # Use representative layers for the long context rebuild.
            layers = range(len(blocks)) if length < 1024 else (0, 15, 31, 47)
            x = torch.randn(1, length, width, dtype=torch.bfloat16, device=device, generator=gen)
            for i in layers:
                ref = native(blocks[i], x)
                got = candidate(blocks[i], x)
                _equal(ref, got, f"{kind} layer={i} tokens={length}")
                result["comparisons"] += 1
            if length in (1, 5, 17):
                timings = {}
                for tag, fn in (("native", native), ("candidate", candidate)):
                    torch.cuda.synchronize(device)
                    start = time.perf_counter()
                    for block in blocks:
                        fn(block, x)
                    torch.cuda.synchronize(device)
                    timings[tag] = (time.perf_counter() - start) * 1000
                result["ms"][str(length)] = timings
        # Exercise heavily imbalanced dispatch with empty experts.
        repeated = x[:, :1].expand(1, 33, -1).contiguous()
        for i in (0, 23, 47):
            _equal(
                native(blocks[i], repeated),
                candidate(blocks[i], repeated),
                f"{kind} layer={i} repeated=33",
            )
            result["comparisons"] += 1
    return result


@torch.inference_mode()
def selftest():
    """Small CPU check using HF's own expert block. Needs no model weights."""
    from types import SimpleNamespace
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeThinkerTextSparseMoeBlock,
    )

    cfg = SimpleNamespace(
        hidden_size=32,
        moe_intermediate_size=48,
        num_experts=16,
        num_experts_per_tok=4,
        norm_topk_prob=True,
        hidden_act="silu",
    )
    n = 0
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        block = Qwen3OmniMoeThinkerTextSparseMoeBlock(cfg).eval().to(torch.bfloat16)
        _prepare([block], "sorted")
        for length in (1, 5, 6, 17, 127):
            x = torch.randn(1, length, 32).bfloat16()
            _equal(block(x), _sorted(block, x), f"CPU sorted T={length}")
            _, _, ids = _routes(block, x[0])
            order, ends, t, k = _layout(ids, block._speed_limits)
            rows = order.remainder(t)
            pos = _destinations(order, t, k).long()
            assert torch.equal(rows[pos], torch.arange(t)[:, None].expand(-1, k))
            assert torch.equal(ids.T.reshape(-1)[order][pos], ids.sort(1).values)
            a = 0
            for expert_id, b in enumerate(ends.tolist()):
                slots, tokens = torch.where(ids.T == expert_id)
                assert torch.equal(order[a:b], slots * t + tokens)
                a = b
            n += 1
    return {"cpu_cases": n, "exact": True}
