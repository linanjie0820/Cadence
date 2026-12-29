"""Supervised recovery from skipped emissions, with no WAIT labels on the hidden interval."""

from hashlib import sha256
from random import Random


def replay(row, writes, num, mode):
    assert mode in ("skip_v1", "skip_v2", "burst_v1") and num > 0
    # One immutable draw for each utterance, invariant to loader and training seed.
    rng = Random(
        int.from_bytes(sha256(("tick/skip/v1/" + row["sample_id"]).encode()).digest()[:8], "big")
    )
    n = num
    masked = set()
    moved = []
    w = dict(writes)
    # Split the utterance into regions and perturb at most one interval in each.
    # Keep untouched records and tails. Never lend a subsequent source frame to an earlier position.
    freq = 45 if mode == "skip_v1" else 29
    offset = rng.randrange(freq)
    for left in range(1 - offset, n + 1, freq):
        L = max(1, left)
        R = min(n - 1, left + freq - 3)
        if R - L < 6 or rng.random() > 0.82:
            continue
        k = (
            rng.choice((1, 1, 2, 2, 3, 4, 5, 7))
            if mode != "burst_v1"
            else rng.choice((3, 4, 5, 6, 8, 10))
        )
        if R - L <= k:
            continue
        # The teacher had an item ready to emit. Skip its emission in the KV history.
        cand = [i for i in range(L, R - k + 1) if w.get(i, "").strip()]
        if not cand:
            continue
        first = rng.choice(cand)
        last = first + k
        back = "".join(w.get(i, "") for i in range(first, last + 1))
        if len(back) > 60:
            continue
        for i in range(first, last):
            w[i] = ""
            masked.add(i)
        w[last] = back
        moved.append((first, last))
    assert "".join(w.get(i, "") for i in range(1, n + 1)) + row["eof_text"] == row["target_text"]
    return w, masked, moved


def mask(labels, eid, num, drop):
    # Drop read labels only after serialization. In stream_clock_v1 EOT is
    # supervised by the logits BEFORE the next (masked) acoustic prefix.
    count = 0
    for pos, v in enumerate(labels):
        if v != eid:
            continue
        count += 1
        if count in drop:
            assert pos and labels[pos - 1] == -100
            labels[pos] = -100
    assert count == num + 1
    return labels


def test():
    for seed in range(50):
        for mode in ("skip_v1", "skip_v2", "burst_v1"):
            n = 197
            w = {i: " %d" % i for i in range(1, n + 1, 2)}
            r = dict(sample_id=str(seed), eof_text=".", target_text="".join(w.values()) + ".")
            a, drop, q = replay(r, w, n, mode)
            assert (a, drop, q) == replay(r, w, n, mode)
            prev = 0
            for i, j in q:
                assert prev < i < j < n
                assert all(a[x] == "" for x in range(i, j))
                prev = j
            for k in range(1, n + 1):
                obs = "".join(a.get(i, "") for i in range(1, k + 1))
                exp = "".join(w.get(i, "") for i in range(1, k + 1))
                assert exp.startswith(obs)
                if k not in drop:
                    assert obs == exp
            assert mask([-100, -100, 23] * (n + 1), 23, n, drop).count(23) == n + 1 - len(drop)
    print("SKIP_OK")


if __name__ == "__main__":
    test()
