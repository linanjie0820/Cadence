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


def get(state, wave, tasks):
    import torch

    tape = follow(state)
    raw = []
    closed = {tag: [] for tag in tasks}
    last = {tag: 0 for tag in tasks}
    count = 0
    for t, p in enumerate(range(0, len(wave), 6400), 1):
        z = state.push(wave[p : p + 6400])
        raw.append(z)
        joint = {}
        for tag, ends in tasks.items():
            current = closed[tag]
            current.append(z)
            if t not in ends:
                continue
            k = min(len(tape), t - last[tag])
            last[tag] = t
            if k < 2:
                continue
            if k not in joint:
                widths = list(map(len, raw[-k:]))
                q = project(state, tape, k, 0)[0]
                assert sum(widths) == len(q)
                joint[k] = q.split(widths)
                count += 1
            current[-k:] = joint[k]
    out = {tag: torch.cat(arr) for tag, arr in closed.items()}
    return torch.cat(raw), out, count
