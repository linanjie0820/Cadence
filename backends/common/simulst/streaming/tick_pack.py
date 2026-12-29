"""Bounded phrase grouping on the immutable 400ms release.

Each nonempty input is a word-safe target unit already timed by the teacher.
Merging never advances a target. A group is released at its last member's
existing evidence time. No new clock instants or fixed safety delay are added.
"""

# DP cost = turns + underfilled chunks + delay in content-weighted ticks.
SPECS = {
    "light": (1.15, 2, 6.0),
    "medium": (0.6, 3, 8.0),
    "heavy": (0.26, 4, 10.0),
    "dense": (0.14, 5, 12.0),
}


def size(s, src):
    if src == "en":
        return max(
            0.5, sum(1.0 if "\u3400" <= x <= "\u9fff" else 0.35 if x.isalnum() else 0.08 for x in s)
        )
    return max(0.5, sum(1.0 for x in s if not x.isspace()) / 3.0)


def brk(s):
    v = s.rstrip(" \t”\"'’）)]》")
    if v.endswith(tuple(".。?!！？:：;；")):
        return 2
    if v.endswith(tuple(",，—、")):
        return 1
    return 0


def grouped(row, spec):
    lam, cap, load = SPECS[spec]
    src = row["source_language"]
    items = row["writes"]
    n = len(items)
    weight = [size(s, src) for k, s in items]
    breaks = [brk(s) for k, s in items]
    assert all(items[i - 1][0] < items[i][0] for i in range(1, n))
    best = [0.0] + [float("inf")] * n
    back = [None] * (n + 1)
    for i in range(n):
        amount = 0.0
        delay = 0.0
        cross = 0.0
        for j in range(i, -1, -1):
            wait = items[i][0] - items[j][0]
            if wait > cap or (j != i and breaks[j] == 2):
                break
            amount += weight[j]
            if j != i:
                if amount > load * 2:
                    break
                if breaks[j]:
                    cross += 0.7
            delay += weight[j] * wait
            # Keep large ready units and full sentences responsive.
            cost = best[j] + 1.0 + cross + lam * delay / 4.0 + max(0.0, 1.0 - amount / load) ** 2
            if cost < best[i + 1]:
                best[i + 1] = cost
                back[i + 1] = j
    bins = []
    i = n
    while i:
        b = back[i]
        assert b is not None and b < i
        bins.append((b, i))
        i = b
    return list(reversed(bins))


def pack(row, spec, report=None):
    if spec == "raw":
        return row
    w = row["writes"]
    new = []
    for i, j in grouped(row, spec):
        t = w[j - 1][0]
        new.append([t, "".join(s for k, s in w[i:j])])
        if report is not None:
            for k, s in w[i:j]:
                report.append(
                    (row["source_language"], size(s, row["source_language"]), t - k, t == k, i == 0)
                )
    assert "".join(s for _, s in new) + row["eof_text"] == row["target_text"]
    return dict(row, writes=new)
