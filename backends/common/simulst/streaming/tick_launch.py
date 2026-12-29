"""Anchor the first word-safe emission at its original evidence time.
Never change a word or move any item before its evidence. Group only the tail.
"""

from .tick_pack import grouped

SPECS = {
    "first": ("medium", "begin"),
    "heavy": ("heavy", "begin"),
    "resume": ("heavy", "pause"),
    "sent": ("heavy", "sent"),
    "control": ("medium", "control"),
}


def group(row, mode):
    from .tick_pack import brk

    rule, anchor = SPECS[mode]
    raw = row["writes"]
    assert raw
    output = []
    i = 0

    def pack(a, b):
        if a >= b:
            return
        v = raw[a:b]
        for j, k in grouped(dict(row, writes=v), rule):
            output.append([v[k - 1][0], "".join(s for _, s in v[j:k])])

    for j, (t, s) in enumerate(raw):
        take = not j and anchor != "control"
        if j and anchor in ("pause", "sent"):
            take = t - raw[j - 1][0] >= 7 or (anchor == "sent" and brk(raw[j - 1][1]) == 2)
        if take:
            pack(i, j)
            output.append([t, s])
            i = j + 1
    pack(i, len(raw))
    assert "".join(x for t, x in output) + row["eof_text"] == row["target_text"]
    if anchor != "control":
        assert output[0] == list(raw[0])
    return dict(row, writes=output)
