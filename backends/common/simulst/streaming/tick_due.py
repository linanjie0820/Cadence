"""Train on missed whole releases and incomplete, word-safe releases.
The required action remains WRITE if there is any uncommitted ready text.
All corruption happens in the simulated past after true availability.
"""

from .tick_launch import group as launch
from .tick_sync import emit_stream, group as sync
from .tick_replay import replay
from hashlib import sha256


TRAJECTORIES = ("adaptive", "direct", "fixed", "hibiki", "infini")


def grouping_mode(trajectory):
    if trajectory not in TRAJECTORIES:
        raise ValueError(f"Unsupported trajectory: {trajectory}")
    return "precomputed_chunks" if trajectory in ("hibiki", "infini") else "heavy"


def schedule(row, mode):
    if mode == "precomputed_chunks":
        # These baselines already specify chunk boundaries. Replay still runs.
        return row
    if mode in ("first", "heavy", "control", "resume"):
        return launch(row, mode)
    if mode in ("phrase", "room", "wide"):
        return sync(row, mode)
    assert mode.startswith("lead_")
    raw = row["writes"]
    first, text = raw[0]
    n = (row["num_samples"] + 6399) // 6400
    later = {t - first: s for t, s in raw[1:]}
    scheduled = [[first, text]] + [
        [i + first, v] for i, v in emit_stream(later, n - first, row["source_language"], mode[5:])
    ]
    assert "".join(x for i, x in scheduled) + row["eof_text"] == row["target_text"]
    return dict(row, writes=scheduled)


def simulate(row, mode, noise):
    n = (row["num_samples"] + 6399) // 6400
    plan = schedule(row, mode)
    source = dict(plan["writes"])
    if noise == "none":
        return source, set(), []
    assert noise in ("skip", "more", "partial", "cold", "long")
    method = {"more": "skip_v2", "long": "burst_v1"}.get(noise, "skip_v1")
    w, skip, moved = replay(plan, source, n, method)
    if noise == "partial":
        # Some missed releases are interrupted after a proper nonempty
        # prefix. The remainder survives to the catch-up round.
        beginnings = {b: a for (a, _), (b, _) in zip([[0, ""]] + plan["writes"], plan["writes"])}
        for a, b in moved:
            v = [s for t, s in row["writes"] if beginnings[a] < t <= a]
            if len(v) < 2:
                continue
            front = "".join(v[: (len(v) + 1) // 2])
            assert source[a].startswith(front) and w[b].startswith(front) and front != source[a]
            w[a] = front
            skip.remove(a)
            w[b] = w[b][len(front) :]
            assert w[b]
    if noise == "cold":
        key = sha256(("onset/" + row["sample_id"]).encode()).digest()
        a = plan["writes"][0][0]
        b = min(n, a + 1 + (key[1] % 4))
        if key[0] < 86 and a < b and not any(i <= b for i, j in moved) and w[a]:
            payload = "".join(w.get(t, "") for t in range(a, b + 1))
            if len(payload) <= 60:
                for t in range(a, b):
                    w[t] = ""
                    skip.add(t)
                w[b] = payload
                moved = [(a, b)] + moved
    assert "".join(w.get(i, "") for i in range(1, n + 1)) + row["eof_text"] == row["target_text"]
    return w, skip, moved
