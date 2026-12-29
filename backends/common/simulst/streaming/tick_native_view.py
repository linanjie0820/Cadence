"""Train one action per new 400 ms block and an irrevocable lexical WRITE.
The timeline is the original pulse schedule with duration-free group ends.
Branching happens only inside the SFT attention mask.
"""

import hashlib, functools, json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from .tick_pulse import AUDIO, START, WRITE, READ
from .tick_due import grouping_mode, simulate


def digest(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def schedule(row):
    mode = grouping_mode(row.get("trajectory", "adaptive"))
    due, masked, _ = simulate(row, mode=mode, noise="skip")
    cut = sorted(k for k, v in due.items() if v)
    assert not set(cut) & set(masked)
    assert "".join(due[k] for k in cut) + row["eof_text"] == row["target_text"]
    return cut, masked


def layout(seq, row, vectors, audit=False):
    x, y = seq
    length = len(x)
    ends, skipped = schedule(row)
    n = (row["num_samples"] + 6399) // 6400
    # labels at p are predicted by representation p-1.
    action = (x[:-1].eq(AUDIO) | x[:-1].eq(START)) & y[1:].ne(-100)
    pos = (torch.where(action)[0] + 1).tolist()
    assert len(pos) == n and all(1 <= k <= n for k in ends)
    points = [0] + ends + ([n] if not ends or ends[-1] != n else [])
    assert y[pos].tolist() == [WRITE if j in set(ends) | skipped else READ for j in range(1, n + 1)]
    times = [vectors(min(i * 6400, row["num_samples"])) for i in range(n + 1)]
    assert times[0] == 0 and int(x.eq(AUDIO).sum()) == times[-1]
    plan = []
    for a, b in zip(points, points[1:]):
        # Copy the raw 400 ms speech positions and one unsupervised
        # landing slot for the label predicted at the last frame.
        lo = pos[a] - max(1, times[a + 1] - times[a])
        hi = pos[b - 1]
        assert hi - lo == sum(max(1, times[k] - times[k - 1]) for k in range(a + 1, b + 1))
        plan.append((lo, hi))
    total = length + sum(b - a + 1 for a, b in plan)
    ids = torch.empty(total, dtype=x.dtype)
    labels = torch.full_like(ids, -100)
    branch = torch.zeros_like(ids)
    cut = torch.full_like(ids, -1)
    ids[:length] = x
    labels[:length] = y
    labels[pos] = -100
    offset = length
    for lo, hi in plan:
        stop = offset + hi - lo
        ids[offset:stop] = x[lo:hi]
        ids[stop] = READ
        labels[offset + 1 : stop + 1] = y[lo + 1 : hi + 1]
        branch[offset : stop + 1] = offset
        cut[offset : stop + 1] = lo
        if audit:
            assert bool((x[lo:hi].eq(AUDIO) | x[lo:hi].eq(START)).all())
            assert not (x[lo - 1] == AUDIO or x[hi] == AUDIO)
            assert torch.equal(labels[offset + 1 : stop + 1], y[lo + 1 : hi + 1])
            assert int(cut[stop] - branch[stop]) + stop == hi
        offset = stop + 1
    assert offset == total and int(ids.eq(AUDIO).sum()) == 2 * times[-1]
    assert torch.equal(labels[length:][labels[length:] >= 0], y[pos])
    assert int(labels.ne(-100).sum()) == int(y.ne(-100).sum())
    return ids, labels, cut, branch


@functools.lru_cache(maxsize=2)
def load(base, stamp):
    p = Path(base) / "verified.json"
    assert digest(p) == stamp
    data = json.loads(p.read_bytes())
    assert (
        digest(p.parent / "binding.json") == data["binding"]
        and len(data["items"]) == json.loads((p.parent / "binding.json").read_bytes())["count"]
    )
    return data


def views(row, spec):
    path = spec["path"]
    item = row["sample_id"]
    meta = load(path, spec["sha"])
    rel, checksum, n = meta["items"][item]
    p = Path(path) / rel
    assert digest(p) == checksum
    with np.load(p, allow_pickle=False) as f:
        assert str(f["binding"]) == meta["binding"] and str(f["key"]) == item
        assert f["boundaries"].tolist() == schedule(row)[0]

        def get(k):
            val = torch.from_numpy(f[k]).view(torch.bfloat16)
            assert val.shape == (n, 2048)
            return val

        raw = get("raw")
        kind = spec["kind"]
        if kind == "raw":
            return raw, raw
        if kind != "write":
            raise ValueError(f"Unsupported acoustic view: {kind}")
        return get("write"), raw


def batch(col, rows, waves, ms, vectors):
    assert col.causal and ms == 400 and col.due_supervision
    parts = []
    audio = []
    for r in rows:
        seq = col.plan(r, ms)
        z = layout(seq, r, vectors)
        parts.append(z)
        main, probe = views(r, col.native)
        assert int(z[0].eq(AUDIO).sum()) == 2 * len(main)
        audio.extend([main, probe])
    m = max(len(q[0]) for q in parts)
    assert m <= col.max_length

    def pack(rows, v):
        y = pad_sequence(rows, batch_first=True, padding_value=v)
        return torch.nn.functional.pad(y, (0, (-m) % 16), value=v)

    x, y, c, b = (
        pack(s, v) for s, v in zip(zip(*parts), (col.protocols["en"].pad_id, -100, -2, 0))
    )
    return dict(
        input_ids=x,
        labels=y,
        attention_mask=c.ne(-2).long(),
        tree_cut=c,
        tree_branch=b,
        waves=waves,
        audio_embeddings=torch.cat(audio, dim=0),
        acoustic_block_samples=6400,
    )
