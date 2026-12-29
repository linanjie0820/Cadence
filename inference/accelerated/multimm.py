"""Frozen, non-overlapping BF16 expert projections. No launches for singleton-only inputs."""

import torch
import triton
import triton.language as tl


@triton.jit
def _multi(
    x,
    ptrs,
    ends,
    out,
    N: tl.constexpr,
    K: tl.constexpr,
    SCAN: tl.constexpr,
    B: tl.constexpr,
    BK: tl.constexpr,
):
    col = tl.program_id(0)
    slot = tl.program_id(1)
    if SCAN:
        # Every interval of >=2 rows contains an odd row. Assign this expert
        # to its FIRST odd row only. The 128 end offsets fit in two warps.
        odd = 2 * slot + 1
        end_vec = tl.load(ends + tl.arange(0, 128))
        e = tl.sum((end_vec <= odd).to(tl.int32), axis=0)
    else:
        e = slot
    hi = tl.load(ends + e).to(tl.int32)
    lo = tl.load(ends + e - 1, mask=e > 0, other=0).to(tl.int32)
    m = hi - lo
    if (m < 2) | (m > 16):
        return
    if SCAN:
        if (lo | 1) != odd:
            return
    w = tl.load(ptrs + e).to(tl.pointer_type(tl.bfloat16))
    i = tl.arange(0, 16)
    j = tl.arange(0, B) + col * B
    t = tl.arange(0, BK)
    acc = tl.full((16, B), 0, tl.float32)
    for h in range(0, K, BK):
        a = tl.load(x + (lo + i[:, None]) * K + (t[None, :] + h), mask=i[:, None] < m, other=0.0)
        b = tl.load(w + j[None, :] * K + (t[:, None] + h))
        acc = tl.dot(a, b, acc)
    tl.store(out + (lo + i[:, None]) * N + j[None, :], acc, mask=i[:, None] < m)


def launch(x, ptrs, ends, out):
    """Write *only* expert groups of 2..16 rows. Return out, in the current stream.

    ptrs contains device addresses of 128 live contiguous BF16 [N,K] weights.
    ends is their monotone inclusive prefix sum of row counts, ending at rows.
    Both are trusted device metadata. Never bring them back to the CPU.
    """
    rows, k = x.shape
    n = out.shape[1]
    assert (n, k) in ((768, 2048), (2048, 768))
    assert x.is_cuda and x.device == ptrs.device == ends.device == out.device
    assert x.dtype == out.dtype == torch.bfloat16 and out.shape == (rows, n)
    assert ends.dtype == ptrs.dtype == torch.int64 and ends.shape == ptrs.shape == (128,)
    assert (
        x.is_contiguous() and out.is_contiguous() and ptrs.is_contiguous() and ends.is_contiguous()
    )
    if rows >= 2:
        scan = rows <= 128
        _multi[(n // 64, rows // 2 if scan else 128)](
            x,
            ptrs,
            ends,
            out,
            n,
            k,
            scan,
            64,
            64,
            num_warps=2,
        )
    return out
