"""Refresh only a suffix of the actual audio already delivered. The
persistent acoustic cache remains unchanged. No 2-second clock is used.
"""

from collections import deque


def follow(rolling):
    assert rolling.block == rolling.hop == 6400
    raw = deque(maxlen=20)
    push = rolling.front.push

    def add(x):
        out = push(x)
        raw.append(out)
        return out

    rolling.front.push = add
    return raw


def project(rolling, tape, k, past=0):
    """Attend jointly over k speech blocks plus up to past older blocks.
    The result replaces k (at most 20) blocks. Only nonempty blocks have KV.
    """
    import torch
    from simulst.streaming.block_causal import attend, project_audio

    assert 1 <= k <= len(tape) <= 20 and 0 <= past <= 19
    vec = list(tape)
    widths = list(map(len, vec[-k:]))
    n = sum(widths)
    assert n <= 104
    if not n:
        return None
    keep = sum(bool(u) for u in widths)
    allblocks = [x for x in vec if len(x)]
    hist = rolling.history
    tower = rolling.front.tower
    assert len(hist) == len(tower.layers) and keep <= len(hist[0])
    used = min(keep + past, len(allblocks), len(hist[0]))
    xs = allblocks[-used:]
    sizes = [t[0].shape[1] for t in hist[0]]
    assert list(map(len, xs)) == sizes[-used:]
    x = torch.cat(xs)
    for layer, h in zip(tower.layers, hist):
        assert len(h) == len(sizes)
        x = attend(layer, x, history=list(h)[:-used])
    projected = project_audio(tower, x)[-n:]
    assert projected.shape[0] == n
    return projected, used, sum(sizes) - n


def mixture(before, after, amount):
    assert before.shape == after.shape
    if amount == 0:
        return before
    if amount == 1:
        return after.to(before)
    return before.float().lerp(after.float(), amount).to(before)
