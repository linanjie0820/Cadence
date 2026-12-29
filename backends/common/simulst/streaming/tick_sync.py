"""Online grouping of teacher-approved pieces, plus optional missed-action supervision.

The controller sees only the current/past released text, silence since its last
release, and the number of 400 ms ticks since its last emission. No inspection
of upcoming text at any decision. The final partial chunk can flush a remainder.
"""

from .tick_pack import size, brk

SPECS = {
    "rapid": (6.0, 4),
    "phrase": (8.0, 5),
    "room": (10.0, 6),
    "wide": (12.0, 7),
    "open": (9.0, 5),
}


def emit_stream(w, n, src, mode, flush=True):
    quota, cap = SPECS[mode]
    waiting = ""
    load = 0.0
    last = 0
    start = 0
    fresh = 0
    # cap controls the maximum age of a pending unit, not the LLM cadence.
    for i in range(1, n + 1):
        new = w.get(i, "")
        if new:
            if not waiting:
                start = i
            waiting += new
            load += size(new, src)
            fresh = i
        if not waiting:
            continue
        tick = i - last
        age = i - start
        critical = brk(waiting)
        # A strong punctuation boundary, a ready phrase, or a pause with text due.
        if mode == "open":
            due = (
                load >= quota
                or critical == 2
                or age + 1 >= cap
                or (critical == 1 and load >= quota * 0.5)
                or (load >= quota * 0.4 and i - fresh >= 1)
            )
        else:
            # Every elapsed tick reduces the remaining amount of text needed.
            factor = 1.0 - 0.12 * min(cap - 1, max(0, tick - 1))
            due = (
                load >= quota * factor
                or critical == 2
                or (critical and load >= quota * 0.42)
                or tick >= cap
                or (i > fresh and tick >= 3)
            )
        if due or (flush and i == n):
            yield i, waiting
            last = i
            waiting = ""
            load = 0.0


def group(row, mode):
    n = (row["num_samples"] + 6399) // 6400
    w = row["writes"]
    if mode == "raw":
        return row
    v = [[i, s] for i, s in emit_stream(dict(w), n, row["source_language"], mode)]
    assert "".join(x for _, x in v) + row["eof_text"] == row["target_text"]
    return dict(row, writes=v)
