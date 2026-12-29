"""Use a dedicated exact A800 GEMV and tensor-core GEMM, with native fallback on long inputs."""

from types import MethodType, FunctionType
import torch
from . import route_speed as base, route_direct as direct
import ctypes as C
from functools import lru_cache
from pathlib import Path
from .multimm import _multi


@lru_cache(maxsize=1)
def _vec():
    f = C.CDLL(str(Path(__file__).with_name("vec.so"))).dispatch
    f.argtypes = [C.c_void_p] * 5 + [C.c_int] * 3 + [C.c_void_p, C.c_int]
    return f


def one(x, ptrs, ends, ids, out):
    assert (
        x.is_contiguous()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and ids.dtype == torch.int64
        and ids.is_contiguous()
    )
    err = _vec()(
        x.data_ptr(),
        ptrs.data_ptr(),
        ends.data_ptr(),
        ids.data_ptr(),
        out.data_ptr(),
        out.size(1),
        x.size(1),
        x.size(0),
        torch.cuda.current_stream().cuda_stream,
        10,
    )
    if err:
        raise RuntimeError(("vec gemv", err))


def launch(x, ptrs, ends, out):
    k = x.size(1)
    n = out.size(1)
    B = 32 if n == 768 or len(x) <= 48 else 64
    _multi[(n // B, 128)](x, ptrs, ends, out, n, k, False, B, 64, num_warps=2, num_stages=3)


def _prepare(blocks, kind):
    direct._prepare(blocks, "direct")
    for b in blocks:
        b._ptrs = [
            torch.tensor(
                [w.data_ptr() for w in g.w], device=b.gate.weight.device, dtype=torch.int64
            )
            for g in b._speed_groups
        ]


def _hybrid(b, h):
    base._guard(b, h)
    x = h.view(-1, h.size(-1))
    if x.size(0) > 64:
        return base._packed(b, h)
    logits, p, ids = base._routes(b, x)
    T, K = ids.shape
    ordered, idx = ids.T.contiguous().view(-1).sort(stable=True)
    ends = torch.searchsorted(ordered, b._speed_limits)
    weights = p.T.contiguous().view(-1, 1).index_select(0, idx)
    if T == 1:
        routed = x.expand(K, -1).contiguous()
        pos = b._speed_single
    else:
        routed = x.index_select(0, idx.remainder(T))
        pos = base._destinations(idx, T, K)
    fallback = None
    if T > 16:
        seq = ends.tolist()
        if max(v - u for v, u in zip(seq, [0] + seq)) > 16:
            fallback = seq

    def mm(x, which):
        g = b._speed_groups[which]
        if fallback is not None:
            return g.project(x, fallback, False)
        ptr = b._ptrs[which]
        y = x.new_empty((x.size(0), g.n))
        one(x, ptr, ends, ordered, y)
        if T > 1:
            launch(x, ptr, ends, y)
        return y

    mid = torch.nn.functional.silu(mm(routed, 0)) * mm(routed, 1)
    z = mm(mid, 2)
    return b._speed_sum(z * weights, pos, False).view_as(h), logits


def install(model, kind="vec"):
    blocks = base._blocks(model, "packed")
    _prepare(blocks, kind)
    for b in blocks:
        b.forward = MethodType(_hybrid, b)
    return dict(kind=kind)


def check(model, kind="vec"):
    f = FunctionType(
        base.check.__wrapped__.__code__,
        dict(vars(base), _prepare=_prepare, _KINDS={"packed": _hybrid}),
    )
    with torch.inference_mode():
        return dict(f(model, "packed"), kind=kind)
