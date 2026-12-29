def mask(c, b, dtype):
    import torch

    # Every row has nonempty attention support. Padded queries only see token 0.
    v = torch.arange(c.size(1), device=c.device)
    j = v[None, None, :]
    i = v[None, :, None]
    before = j < c[:, :, None]
    local = (b[:, :, None] <= j) & (j <= i)
    allowed = torch.where((c == -2)[:, :, None], j == 0, before | local)
    p = torch.where(c >= 0, c + v - b, v)
    p = torch.where(c == -2, 1, p)
    bias = torch.zeros_like(allowed, dtype=dtype).masked_fill_(~allowed, -float("inf"))
    return bias[:, None], p[None].expand(3, -1, -1)
