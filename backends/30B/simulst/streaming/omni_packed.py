"""Pack token routes for frozen Omni experts, preserving native GEMMs and BF16 addition order."""

from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load

    return load(
        name="simulst_omni_packed_mm_v1",
        sources=[str(Path(__file__).with_name("omni_packed_mm.cpp"))],
        extra_cflags=["-O2"],
        verbose=False,
    )


@triton.jit
def _sum_routes_kernel(
    values,
    positions,
    result,
    WIDTH: tl.constexpr,
    TOP: tl.constexpr,
    REVERSE: tl.constexpr,
    CHUNK: tl.constexpr,
):
    token = tl.program_id(0)
    cols = tl.program_id(1) * CHUNK + tl.arange(0, CHUNK)
    total = tl.full((CHUNK,), 0, tl.float32)
    for j in tl.static_range(TOP):
        slot = TOP - 1 - j if REVERSE else j
        row = tl.load(positions + token * TOP + slot)
        part = tl.load(values + row * WIDTH + cols, mask=cols < WIDTH, other=0.0)
        # Upstream's per-expert BF16 index_add_ rounds after every addition.
        total = (total + part.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tl.store(result + token * WIDTH + cols, total, mask=cols < WIDTH)


def _sum_routes(values, positions, reverse):
    values = values.contiguous()
    tokens, top = positions.shape
    width = values.size(1)
    result = values.new_empty((tokens, width))
    _sum_routes_kernel[(tokens, triton.cdiv(width, 256))](
        values, positions, result, width, top, reverse, 256
    )
    return result


class _ExpandRoutes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, rows, positions):
        ctx.save_for_backward(positions)
        return inputs.index_select(0, rows)

    @staticmethod
    def backward(ctx, grad):
        (positions,) = ctx.saved_tensors
        return _sum_routes(grad, positions, True), None, None


class _MergeRoutes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, rows, positions):
        ctx.save_for_backward(rows)
        return _sum_routes(inputs, positions, False)

    @staticmethod
    def backward(ctx, grad):
        (rows,) = ctx.saved_tensors
        return grad.index_select(0, rows), None, None


class _FrozenProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, group, ends):
        ctx.group, ctx.ends = group, ends
        return group.project(inputs, ends, False)

    @staticmethod
    def backward(ctx, grad):
        return ctx.group.project(grad.contiguous(), ctx.ends, True), None, None


def _projection_groups(block):
    first = block.experts[0].gate_proj.weight
    cached = getattr(block, "_packed_expert_groups", None)
    if cached is None or cached[0] != first.data_ptr() or cached[1] != first.device:
        make_group = _extension().FrozenExpertGroup
        groups = [
            make_group([getattr(expert, name).weight for expert in block.experts])
            for name in ("gate_proj", "up_proj", "down_proj")
        ]
        # These are local references to existing frozen weights, never DDP buffers.
        cached = (first.data_ptr(), first.device, groups)
        block._packed_expert_groups = cached
    return cached[2]


def packed_expert_forward(block, hidden_states):
    if not block.training:
        return type(block).forward(block, hidden_states)
    inputs = hidden_states.reshape(-1, hidden_states.size(-1))
    router_logits = block.gate(inputs)
    probs, expert_ids = torch.topk(
        torch.softmax(router_logits, dim=1, dtype=torch.float32), block.top_k, dim=-1
    )
    if block.norm_topk_prob:
        probs = probs / probs.sum(dim=-1, keepdim=True)
    probs = probs.to(inputs.dtype)

    # Match the slot-first traversal of torch.where for every individual expert.
    sorted_ids, order = expert_ids.T.contiguous().flatten().sort(stable=True)
    rows = order.remainder(inputs.size(0))
    slots = torch.div(order, inputs.size(0), rounding_mode="floor")
    ends = torch.searchsorted(
        sorted_ids, torch.arange(1, block.num_experts + 1, device=inputs.device)
    ).tolist()
    inverse = torch.empty_like(order)
    inverse.scatter_(0, order, torch.arange(order.numel(), device=inputs.device))
    positions = (
        inverse.view(block.top_k, -1).T.gather(1, expert_ids.argsort(dim=1)).int().contiguous()
    )

    routed = _ExpandRoutes.apply(inputs, rows, positions)
    gate, up, down = _projection_groups(block)
    mid = F.silu(_FrozenProjection.apply(routed, gate, ends)) * _FrozenProjection.apply(
        routed, up, ends
    )
    values = _FrozenProjection.apply(mid, down, ends)
    # Preserve the contiguous [token, top-k] gradient layout of the native router.
    weights = probs.reshape(-1).index_select(0, rows * block.top_k + slots).unsqueeze(1)
    merged = _MergeRoutes.apply(values * weights, rows, positions)
    return merged.view_as(hidden_states), router_logits
