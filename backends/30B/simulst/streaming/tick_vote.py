"""Supervised two-action head on the last frame of each 400 ms input.

The input serialization is identical to stream_clock_v1. At the state
immediately before audio_end, supervised READ/WRITE is a 2-way softmax
over two independently optimized parameters. At a WRITE,
the next state (audio_end) predicts the first lexical token. At a READ,
it has no lexical loss. Text stop and SOURCE_END keep their original CE.
"""

import math

WRITE, READ, AUDIO_END = 151644, 151645, 151670


def relabel(ids, labels, n):
    c = 0
    for p, t in enumerate(ids):
        if t != AUDIO_END:
            continue
        c += 1
        assert p > 0 and labels[p] == -100
        nxt = labels[p + 1]
        if nxt == -100:
            continue  # masked corruption
        if nxt == READ:
            labels[p] = READ
            labels[p + 1] = -100
        else:
            labels[p] = WRITE
    assert c == n
    return labels


def loss(policy, head, hid, gate, tgt, weight):
    import torch
    import torch.nn.functional as F

    # Only materialize the full vocabulary at lexical predictions, STOP or EOF.
    assert head.bias is None
    body = ~gate
    features, targets = hid[body], tgt[body]

    def lexical(x, y):
        return F.cross_entropy(head(x).float(), y, reduction="none")

    if torch.is_grad_enabled() and len(features) > 512:
        from torch.utils.checkpoint import checkpoint

        lex = torch.cat(
            [
                checkpoint(lexical, x, y, use_reentrant=False, preserve_rng_state=False)
                for x, y in zip(features.split(512), targets.split(512), strict=True)
            ]
        )
    else:
        lex = lexical(features, targets)
    pair = policy(hid[gate])
    act = F.cross_entropy(pair.float(), tgt[gate] - WRITE, reduction="none")
    out = torch.empty(tgt.shape, device=tgt.device, dtype=torch.float32)
    out[body] = lex
    out[gate] = act * weight
    return out


def distribution(y, forbidden):
    # Recover a proper joint first-token distribution for tracing/calibration.
    # Read-vs-Write odds are independent of the entropy of the lexical softmax.
    import torch

    assert y.ndim == 2 and y.shape[0] >= 2
    z = y[-1].float().clone()
    z[list(forbidden) + [READ]] = -torch.inf
    odds = y[-2, READ].float() - y[-2, WRITE].float()
    z[READ] = torch.logsumexp(z, dim=-1) + odds
    return z


def decide(z, bias):
    # In ordinary greedy decoding, the default lexical bias is -2.
    # Center it at 0 for binary READ/WRITE, leaving EOF entirely alone.
    import torch

    l = z.float().clone()
    eot = l[READ].clone()
    l[READ] = -torch.inf
    margin = eot - torch.logsumexp(l, dim=-1)
    l[READ] = torch.where(margin + bias + 2 >= 0, torch.inf, -torch.inf)
    return l


def test():
    import torch
    from torch.nn import functional as f

    torch.manual_seed(1)
    ids = [1, 2, 3, AUDIO_END, 2, 3, AUDIO_END, 4, 5, 2, 3, AUDIO_END, 18, 7, READ]
    lab = [-100] * 4 + [READ, -100, -100, 4, 5, READ, -100, -100, READ, 7, READ]
    lab = relabel(ids, lab, 3)
    assert [x for x in lab if x != -100] == [READ, WRITE, 4, 5, READ, READ, 7, READ]
    hd = torch.nn.Linear(3, AUDIO_END + 2, bias=False)
    h = torch.randn(4, 3, requires_grad=True)
    g = torch.tensor([True, False, False, True])
    t = torch.tensor([READ, 8, READ, WRITE])
    # The two control rows are optimized independently of the vocabulary.
    policy = torch.nn.Linear(3, 2, bias=False)
    weight = 1.75
    actual = loss(policy, hd, h, g, t, weight)
    a = hd(h)
    ideal = f.cross_entropy(a[~g], t[~g], reduction="sum") + weight * f.cross_entropy(
        f.linear(h[g], policy.weight), t[g] - WRITE, reduction="sum"
    )
    torch.testing.assert_close(actual.sum(), ideal)
    parameters = [h, hd.weight, policy.weight]
    p = torch.autograd.grad(actual.sum(), parameters)
    q = torch.autograd.grad(ideal, parameters)
    for x, y in zip(p, q):
        torch.testing.assert_close(x, y)
    a = a.detach()
    for k in (-1.0, 1.0):
        a = a.detach().clone()
        a[-2, READ] = a[-2, WRITE] + k
        z = distribution(a, [WRITE])
        b = z.softmax(-1)
        assert abs(float(b[READ]) - 1 / (1 + math.exp(-k))) < 1e-4
        assert bool(decide(z, -2).argmax().eq(READ)) == (k > 0)
        assert bool(decide(z, -4).argmax().eq(READ)) == False
        assert bool(decide(z, 0).argmax().eq(READ)) == True
    print("VOTE_GRADIENT_AND_POLICY_OK")


if __name__ == "__main__":
    test()
