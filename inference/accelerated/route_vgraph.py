"""Capture unchanged SFMA/Tensor Core math once per shape across layers, one stream."""

import torch
from types import SimpleNamespace, MethodType
from . import route_speed as base, route_vec as vec
from torch.nn import functional as fn


def check(model, kind="vgraph"):
    return vec.check(model, "vgraph")


class Template:
    def __init__(self, block, length):
        self.x = block.gate.weight.new_zeros((1, length, 2048))
        self.tables = torch.stack(block._ptrs)
        self.gate = block.gate.weight.detach().clone()
        self.proxy = SimpleNamespace(
            training=False,
            top_k=block.top_k,
            norm_topk_prob=block.norm_topk_prob,
            gate=lambda x: fn.linear(x, self.gate),
            _speed_groups=block._speed_groups,
            _speed_limits=block._speed_limits,
            _speed_sum=block._speed_sum,
            _speed_single=block._speed_single,
            _ptrs=self.tables.unbind(0),
        )
        for _ in range(3):
            vec._hybrid(self.proxy, self.x)
        torch.cuda.current_stream().synchronize()
        self.graph = torch.cuda.CUDAGraph()
        self.graph.capture_begin()
        try:
            self.res = vec._hybrid(self.proxy, self.x)
        finally:
            self.graph.capture_end()

    def apply(self, b, x):
        self.x.copy_(x)
        self.tables.copy_(b._expert_ptrs_3)
        self.gate.copy_(b.gate.weight)
        self.graph.replay()
        return self.res[0].clone(), self.res[1].clone()


def install(model, kind="vgraph"):
    blocks = base._blocks(model, "packed")
    vec._prepare(blocks, kind)
    with torch.no_grad():
        for b in blocks:
            b._expert_ptrs_3 = torch.stack(b._ptrs)
    d = blocks[0].gate.weight.device
    sizes = [1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    s0 = torch.cuda.current_stream(d)
    side = torch.cuda.Stream(device=d)
    side.wait_stream(s0)
    with (
        torch.no_grad(),
        torch.cuda.stream(side),
        torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
    ):
        table = {m: Template(blocks[0], m) for m in sizes}
        g = torch.Generator(device=d).manual_seed(464)
        for m, t in table.items():
            for i in (0, 1, 23, 47):
                x = torch.randn(1, m, 2048, device=d, dtype=torch.bfloat16, generator=g)
                ref = type(blocks[i]).forward(blocks[i], x)
                base._equal(ref, t.apply(blocks[i], x), f"moe graph {m} {i}")
    side.synchronize()

    def forward(block, h):
        if (
            h.shape[0] == 1
            and h.shape[1] in table
            and torch.cuda.current_stream(d) == s0
            and not torch.is_grad_enabled()
        ):
            return table[h.shape[1]].apply(block, h)
        return vec._hybrid(block, h)

    for b in blocks:
        b.forward = MethodType(forward, b)
    print("GRAPH_MOE_OK", sizes, flush=True)
    return dict(kind=kind)
