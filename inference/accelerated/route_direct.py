"""Frozen inference only, raw CUBLAS calls in the same order as the native mm route."""

import ctypes as C, torch
from pathlib import Path
from . import route_speed as base
from types import MethodType
from functools import lru_cache

B = C.c_size_t
I = C.c_int


@lru_cache(maxsize=1)
def lib():
    f = C.CDLL(str(Path(__file__).with_name("direct.so"))).expert_mm
    f.argtypes = [B, C.POINTER(B), I, I, C.POINTER(I), B, B, I, I, I]
    f.restype = I
    return f


class Group:
    def __init__(self, ws, algo=1):
        self.w = ws
        self.fn = lib()
        self.n, self.k = ws[0].shape
        self.device = ws[0].device
        self.algo = algo
        assert len(ws) == 128 and all(
            w.shape == ws[0].shape
            and w.dtype == torch.bfloat16
            and w.device == self.device
            and w.is_cuda
            and w.is_contiguous()
            and not w.requires_grad
            for w in ws
        )
        self.addr = (B * 128)(*[w.data_ptr() for w in ws])

    def project(self, x, ends, back):
        assert (
            not back
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and x.shape[1] == self.k
            and x.is_contiguous()
            and x.device == self.device
            and x.device.index == torch.cuda.current_device()
        )
        y = x.new_empty((x.size(0), self.n))
        stops = (I * 128)(*ends)
        err = self.fn(
            torch.cuda.current_blas_handle(),
            self.addr,
            128,
            x.size(0),
            stops,
            x.data_ptr(),
            y.data_ptr(),
            self.n,
            self.k,
            self.algo,
        )
        if err:
            raise RuntimeError(("cublasGemmEx", err))
        return y


def _prepare(blocks, kind):
    base._prepare(blocks, "packed")
    for block in blocks:
        block._speed_groups = [
            Group([getattr(expert, name).weight for expert in block.experts])
            for name in ("gate_proj", "up_proj", "down_proj")
        ]


def install(model, kind="direct"):
    blocks = base._blocks(model, "packed")
    _prepare(blocks, kind)
    for block in blocks:
        block.forward = MethodType(base._packed, block)
    return {"kind": kind, "layers": len(blocks)}


def check(model, kind="direct"):
    import types

    # Run the identical isolated reference battery, swapping only the GEMM issuer.
    test = types.FunctionType(base.check.__wrapped__.__code__, dict(vars(base), _prepare=_prepare))
    with torch.inference_mode():
        return dict(test(model, "packed"), kind=kind)
