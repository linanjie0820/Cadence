"""Reference release trajectory and action labels for one selected translation.

The input is a clip, its target units and a forced-history prefix matrix.
The implementation uses NumPy. It does not require speech, a tokenizer, or a GPU.
Run python -m unittest trajectories.test_trajectory for a synthetic bilingual fixture and small exact checks.
"""

import math
import re
import unicodedata
from collections import defaultdict
from hashlib import sha256
from numbers import Integral, Real
from random import Random
import numpy as np


CLIP = 6.0  # maximum log-score range, nats per scored target token
MIN_LIFT = 0.5  # minimum regime contrast to treat a boundary as reliable
PERSIST = 0.60  # fraction of post-change observations on the upper side


def _step(x):
    """x[0] is the pre-sentence prefix. Return one-based boundary and confidence."""
    z = np.maximum(x, x.max() - CLIP)
    n = len(z)
    split = np.arange(1, n)
    sums = np.cumsum(z)
    left = sums[:-1] / split
    right = (sums[-1] - sums[:-1]) / (n - split)
    lift = right - left
    mid = (left + right) * 0.5
    admissible = (lift > 0) & (np.diff(z) > 0) & (z[1:] >= mid)
    if not admissible.any():
        return 1, False
    gain = split * (n - split) / n * lift**2
    j = int(np.argmax(np.where(admissible, gain, -1.0)))
    k = j + 1
    sustained = np.mean(z[k:] >= mid[j])
    # A return to a likely prior after a temporary collapse is not a new fact.
    reliable = (
        lift[j] >= MIN_LIFT and right[j] - z[0] >= MIN_LIFT and sustained >= PERSIST
    )
    # With no sustained change do not convert a lone excursion into a long hold.
    if sustained < PERSIST or right[j] <= z[0]:
        return 1, False
    return k, bool(reliable)


def _span(words, text, s):
    a, b = s["source_start_char"], s["source_end_char"]
    hits = [i for i, w in enumerate(words) if w["char_start"] < b and w["char_end"] > a]
    if not text:
        return hits
    # A preceding word often owns punctuation and spaces from this sentence.
    lexical = [
        i
        for i in hits
        if any(
            c.isalnum()
            for c in text[max(a, words[i]["char_start"]) : min(b, words[i]["char_end"])]
        )
    ]
    return lexical or hits


def _digits(text, words, keys, start, end):
    """Only unambiguous literals shared inside this sentence qualify."""
    nums = defaultdict(list)
    for m in re.finditer(r"\d+(?:[.,]\d+)*", text[start:end]):
        hit = [
            k
            for k in keys
            if words[k]["char_start"] < start + m.end()
            and words[k]["char_end"] > start + m.start()
        ]
        nums[m.group()].append(hit)
    return {q: v[0] for q, v in nums.items() if len(v) == 1 and v[0]}


def _literal_floors(r, span, keys, s):
    src, tgt = r["source_words"], r["target_words"]
    if (
        not r.get("text")
        or not r.get("translation")
        or any("char_start" not in tgt[k] or "char_end" not in tgt[k] for k in keys)
    ):
        return {}
    a = _digits(r["text"], src, span, s["source_start_char"], s["source_end_char"])
    b = _digits(
        r["translation"],
        tgt,
        keys,
        tgt[keys[0]]["char_start"],
        tgt[keys[-1]]["char_end"],
    )
    floor = {}
    for number in a.keys() & b.keys():
        for k in b[number]:
            floor[k] = max(floor.get(k, -1), a[number][-1])
    return floor


def estimate(m):
    # Maximum allowable regret measured in nats per scored token vs the completed sentence.
    before = m[0]
    after = m[-1]
    lift = after - before
    gate = after - np.clip(0.5 * lift, 0.08, 0.65)
    present = m[1:] >= gate
    reverse_count = present[::-1].cumsum(axis=0)[::-1]
    sustained = present & (
        reverse_count * 10 >= 9 * np.arange(len(present), 0, -1)[:, None]
    )
    assert sustained[-1].all()
    onset = sustained.argmax(axis=0)
    solid = (lift >= 0.65) & (after >= -2.7)
    # For targets that were already likely with no source, do not interpret the
    # last high probability as a new fact. Such words inherit a neighbouring anchor.
    return onset, solid


def centers(data, ids, lits):
    tau, solid = estimate(data)
    jump = np.argmax(np.diff(data, axis=0), 0)
    picks = []
    keep = []
    for j, ix in enumerate(ids):
        k, ok = _step(data[:, j])
        cp = k - 1
        if solid[j]:
            # Median of onset of durable near-final confidence, rise in mean, local change.
            p = sorted((int(tau[j]), int(jump[j]), cp))[1]
            # If maximum jump comes early but the reference is still very implausible,
            # require the later, sustained estimator. Never extend beyond that word.
            if p < tau[j] and data[p + 1, j] < data[-1, j] - 2.0:
                p = int(tau[j])
        else:
            p = cp
        picks.append(p)
        keep.append(ok or solid[j] or ix in lits)
    adj = list(picks)
    for j, p in enumerate(picks):
        if ids[j] in lits:
            continue
        # Repair late spikes only if earlier support is compatible with the same translation.
        local = [
            picks[k]
            for k in range(max(0, j - 2), min(len(ids), j + 3))
            if k != j and keep[k]
        ]
        if len(local) < 2 or p <= max(local):
            continue
        m = max(local)
        if not keep[j] or data[m + 1, j] >= data[-1, j] - 1.0:
            adj[j] = m
    ceiling = len(data) - 2
    for j in reversed(range(len(ids))):
        if keep[j]:
            ceiling = adj[j]
        else:
            adj[j] = min(ceiling, adj[j])
    return adj


def solve(x, curve, anchors, parts, floors):
    # x: actual times; curve includes one row for the empty source prefix
    diff = x[:, None] - x[anchors][None, :]
    final = curve[-1]
    prior = curve[0]
    # Confidence saturates: an arbitrarily large single gain cannot block an entire sentence.
    trust = np.clip((final - prior) / 3.0, 0.0, 1.0) * np.clip(
        1.25 + final * 0.25, 0.0, 1.0
    )
    cost = np.maximum(diff, 0) * 0.27 + np.minimum(4.0, np.maximum(-diff, 0)) * (
        0.34 + 0.94 * trust
    )
    deficit = np.clip(final - curve[1:] - 0.8, 0.0, 3.0)
    cost += deficit * (0.23 + 0.8 * trust)
    for k, t in floors.items():
        cost[x < t, k] = np.inf
    path = []
    prev = np.zeros(len(x))
    for i, j in parts:
        # prefix argmin, O(source x target)
        best = np.minimum.accumulate(prev)
        ix = np.maximum.accumulate(
            np.where(np.r_[True, prev[1:] < best[:-1]], np.arange(len(x)), 0)
        )
        path.append(ix)
        prev = best + cost[:, i:j].sum(1)
    assert np.isfinite(prev).any()
    endpoint = int(np.argmin(prev))
    y = np.empty(len(anchors))
    for (i, j), ix in zip(reversed(parts), reversed(path)):
        y[i:j] = x[endpoint]
        endpoint = int(ix[endpoint])
    assert all(y[k] >= t for k, t in floors.items())
    return y.tolist()


def alignment(r, a):
    src, tgt, sents = r["source_words"], r["target_words"], r["sentences"]
    ends = np.array([v["end"] for v in src])
    m = np.asarray(a, dtype=float)
    groups = [[] for _ in sents]
    owner = {
        i: q
        for q, s in enumerate(sents)
        for i in range(s["token_start"], s["token_end"])
    }
    for j, u in enumerate(tgt):
        groups[max(owner[i] for i in u["scored_token_indices"])].append(j)
    times = []
    for keys, s in zip(groups, sents):
        if not keys:
            continue
        span = _span(src, r["text"], s)
        clock = np.array([i for i in span if i == span[-1] or ends[i] < ends[i + 1]])
        mat = m[np.ix_([span[0]] + list(clock + 1), keys)] / np.array(
            [len(tgt[k]["scored_token_indices"]) for k in keys]
        )
        lit = _literal_floors(r, span, keys, s)
        floor = {j: ends[lit[k]] for j, k in enumerate(keys) if k in lit}
        peaks = np.asarray(centers(mat, keys, lit))
        x = ends[clock]
        n = len(keys)
        # If high-information words are still unsupported at the estimated point,
        # require sustained compatibility. A single improbable row is not decisive.
        good = mat[1:] >= mat[-1] - 1.0
        enough = good & (
            good[::-1].cumsum(0)[::-1] * 4 >= 3 * np.arange(len(x), 0, -1)[:, None]
        )
        onset = enough.argmax(0)
        high = (mat[-1] - mat[0] >= 2.0) & (mat[-1] >= -1.5)
        for j in np.flatnonzero(high):
            if not good[peaks[j], j]:
                floor[j] = max(floor.get(j, 0.0), x[onset[j]])
        times.extend(solve(x, mat, peaks, [(j, j + 1) for j in range(n)], floor))
    return np.maximum.accumulate(times)


def schedule(t, w, ratio, catchup=0.09):
    # pace towards local clip density, with elastic catch-up for accumulated work.
    # First word in an empty queue can always start immediately.
    y = []
    free = 0.0
    for mark, load in zip(t, w):
        ready = max(mark, free)
        pressure = (ready - mark) / ratio
        free = ready + ratio * load / (1.0 + catchup * pressure)
        y.append(ready)
    return np.array(y)


def project(r, t, speed, catchup=0.09):
    x = np.array([s["end"] for s in r["source_words"]])
    units = np.array(
        [
            1.0 + 0.32 * (min(len(w["scored_token_indices"]), 4) - 1)
            for w in r["target_words"]
        ]
    )
    span = sum(min(0.8, max(0.0, b - a)) for a, b in zip([0.0, *x[:-1]], x))
    y = schedule(t, units, span / units.sum() / speed, catchup)
    # Nearest actual source boundary, without feeding back rounding error.
    i = np.searchsorted((x[:-1] + x[1:]) / 2, y, side="left")
    return np.maximum(t, x[i]).tolist()


def uncut(r, t, rate=1.17, catchup=0.09):
    x = np.asarray([w["end"] for w in r["source_words"]])
    w = np.array(
        [
            1.0 + 0.32 * (min(len(v["scored_token_indices"]), 4) - 1)
            for v in r["target_words"]
        ]
    )
    span = sum(min(0.8, max(0.0, b - a)) for a, b in zip([0.0, *x[:-1]], x))
    if not span:
        return t.copy()
    return schedule(t, w, span / w.sum() / rate, catchup)


def propose(r, a, t, speed=1.46, catchup=0.09):
    src, w = r["source_words"], r["target_words"]
    x = np.array([v["end"] for v in src])
    base = np.asarray(project(r, t, 1.17, catchup))
    fast = np.asarray(project(r, t, speed, catchup))
    idx = int(
        np.searchsorted(uncut(r, t, catchup=catchup), r["duration"] + 1.0e-7, "right")
    )
    mat = np.asarray(a, float) / [len(v["scored_token_indices"]) for v in w]
    sents = r["sentences"]
    stop = np.searchsorted(
        [v["char_start"] for v in src], [v["source_end_char"] for v in sents]
    )
    owner = {
        i: k
        for k, s in enumerate(sents)
        for i in range(s["token_start"], s["token_end"])
    }
    ids = [owner[max(v["scored_token_indices"])] for v in w]
    col = np.arange(len(w))
    last = stop[ids]
    final = mat[last, col]
    # For a word already delivered to the next sentence, do not let later
    # off-topic continuation veto the completed sentence. Collapse tied input.
    step = np.searchsorted(x, fast, "right")
    observed = mat[np.minimum(step, last), col]
    nxt = np.searchsorted(x, x[np.minimum(step, len(x) - 1)], "right")
    more = mat[np.minimum(nxt, last), col]
    supported = (observed >= np.maximum(final - 0.65, -3.2)) & (more >= final - 1.0)
    y = np.where(supported & (col < idx), fast, base)
    y = np.maximum.accumulate(y)
    assert (y >= t).all() and (y <= base).all() and (y[idx:] == base[idx:]).all()
    return y.tolist(), idx


def _scheduled(r, a, trajectory):
    t = alignment(r, a)
    speed = 1.46
    y, _ = propose(r, a, t, speed=speed)
    i = int(np.searchsorted(uncut(r, t, speed), r["duration"] + 1.0e-7, "right"))
    # If this explicit split would teach a WAIT on the last update even
    # though the uncut schedule can write, close directly on audio.
    grid = lambda s: max(1, int(np.ceil((s - 1.0e-8) / 2)))
    if i < len(y) and (not i or grid(y[i - 1]) < grid(r["duration"])):
        i = len(y)
    # The paired scheduling ablation keeps the adaptive EOF split in both arms.
    if trajectory == "fixed":
        y, _ = propose(r, a, t, speed=speed, catchup=0.0)
    elif trajectory == "direct":
        y = t.tolist()
    return y, i


TRAJECTORIES = ("adaptive", "direct", "fixed", "hibiki", "infini")
RATE = 16000
HOP = 6400
LANGUAGES = {"English": ("en", "zh"), "Chinese": ("zh", "en")}


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, bool)


def _finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)


def _text(value):
    return unicodedata.normalize("NFC", value)


def validate_structure(r):
    """Check text and prefix boundaries before scoring or scheduling."""
    _check(isinstance(r, dict), "Expected a recording dictionary")
    _check(
        r.get("language") in LANGUAGES,
        "Only English and Chinese source languages are supported",
    )
    src_lang, tgt_lang = LANGUAGES[r["language"]]
    _check(
        r.get("source_language", src_lang) in (src_lang, r["language"])
        and r.get("target_language", tgt_lang)
        in (tgt_lang, "English" if tgt_lang == "en" else "Chinese"),
        "Language fields disagree with the source direction",
    )
    for name in ("text", "translation"):
        _check(
            isinstance(r.get(name), str) and r[name].strip(), "Missing or blank " + name
        )
    for name in ("source_words", "target_words", "sentences"):
        _check(
            isinstance(r.get(name), (list, tuple))
            and r[name]
            and all(isinstance(x, dict) for x in r[name]),
            "Expected nonempty " + name,
        )
    dur = r.get("duration")
    _check(_finite(dur) and dur > 0, "Expected a positive duration in seconds")
    if "audio_eof_s" in r:
        _check(
            _finite(r["audio_eof_s"]) and abs(r["audio_eof_s"] - dur) <= 1e-8,
            "Audio EOF disagrees with duration",
        )
    src, tgt = r["source_words"], r["target_words"]
    prev_end = prev_end_char = 0
    for i, word in enumerate(src):
        end = word.get("end")
        a, b = word.get("char_start"), word.get("char_end")
        _check(
            _finite(end) and prev_end <= end <= dur, f"Invalid source end at word {i}"
        )
        _check(
            _integer(a) and _integer(b) and prev_end_char <= a < b <= len(r["text"]),
            f"Invalid source character span at word {i}",
        )
        _check(
            not r["text"][prev_end_char:a].strip(),
            f"Uncovered text before source word {i}",
        )
        if "text" in word:
            _check(word["text"] == r["text"][a:b], f"Incorrect text at source word {i}")
        prev_end, prev_end_char = end, b

    _check(
        prev_end_char == len(r["text"]),
        "Final source prefix must include the full transcript",
    )

    _check(prev_end > 0, "At least one positive source end is required")
    # Token spans are half-open. Separators between sentences can occupy
    # unscored token positions, so consecutive spans need not be adjacent.
    owner = {}
    prev_char = prev_token = 0
    _check(
        all(isinstance(w.get("scored_token_indices"), (list, tuple)) for w in tgt),
        "Expected lists of scored token indices",
    )
    token_count = sum(len(w["scored_token_indices"]) for w in tgt)
    for i, sentence in enumerate(r["sentences"]):
        a, b = sentence.get("source_start_char"), sentence.get("source_end_char")
        l, h = sentence.get("token_start"), sentence.get("token_end")
        _check(
            _integer(a) and _integer(b) and prev_char <= a < b <= len(r["text"]),
            f"Invalid source character span at sentence {i}",
        )
        _check(
            _integer(l) and _integer(h) and prev_token <= l < h and (i > 0 or l == 0),
            f"Invalid target token span at sentence {i}",
        )
        _check(
            any(w["char_start"] < b and w["char_end"] > a for w in src),
            f"No source word in sentence {i}",
        )
        _check(
            not r["text"][prev_char:a].strip(), f"Uncovered source before sentence {i}"
        )
        _check(h - l <= token_count, f"Missing target tokens in sentence {i}")
        owner.update((k, i) for k in range(l, h))
        prev_char, prev_token = b, h

    _check(
        not r["text"][prev_char:].strip(), "Uncovered source suffix after last sentence"
    )
    last_token = -1
    cursor = 0
    for i, word in enumerate(tgt):
        _check(
            isinstance(word.get("text"), str) and word["text"],
            f"Missing text in target unit {i}",
        )
        if "char_start" in word or "char_end" in word:
            _check(
                word.get("char_start") == cursor
                and word.get("char_end") == cursor + len(word["text"]),
                f"Incorrect target character span at unit {i}",
            )
        cursor += len(word["text"])
        ids = word.get("scored_token_indices")
        _check(
            isinstance(ids, (list, tuple)) and ids,
            f"No scored tokens in target unit {i}",
        )
        for k in ids:
            _check(
                _integer(k) and k > last_token and k in owner,
                f"Invalid target token ownership at unit {i}",
            )
            last_token = k
    _check(token_count == len(owner), "Missing scored token in a target sentence")
    if "target_ids" in r:
        _check(
            isinstance(r["target_ids"], list) and len(r["target_ids"]) == prev_token,
            "Target IDs do not end at the last sentence",
        )
        connectors = [i for i in range(prev_token) if i not in owner]
        _check(
            r.get("connector_token_indices", []) == connectors,
            "Connector and sentence spans disagree",
        )
    _check(
        "".join(w["text"] for w in tgt) == r["translation"],
        "Target units do not reconstruct translation",
    )


def _validate(r, matrix):
    validate_structure(r)
    src, tgt = r["source_words"], r["target_words"]
    mat = np.asarray(matrix, dtype=np.float64)
    _check(
        mat.shape == (len(src) + 1, len(tgt)) and np.isfinite(mat).all(),
        "Expected finite log scores with shape (source words + 1, target units)",
    )
    peaks = 1 + np.diff(mat, axis=0).argmax(axis=0)
    for i, word in enumerate(tgt):
        if "peak_source_index" in word:
            _check(
                word["peak_source_index"] == peaks[i],
                f"Matrix peak mismatch at target unit {i}",
            )
    return mat


def compute(row, matrix, trajectory="adaptive"):
    """Return source word ends and the first zero-based unit assigned to SOURCE_END."""
    scores = _validate(row, matrix)
    _check(
        trajectory in ("adaptive", "direct", "fixed"), "Expected a contextual schedule"
    )
    times, eof_from = _scheduled(row, scores, trajectory)
    times = [float(t) for t in times]
    ends = {s["end"] for s in row["source_words"]}
    _check(
        len(times) == len(row["target_words"])
        and sorted(times) == times
        and set(times) <= ends
        and 0 <= eof_from <= len(times),
        "Invalid computed trajectory",
    )
    return times, int(eof_from)


def _normalize(parts, target):
    """Preserve inner whitespace. Emit a composed character only when complete."""
    parts[0][1] = parts[0][1].lstrip()
    parts[-1][1] = parts[-1][1].rstrip()
    writes = [[k, _text(s)] for k, s in parts if s]
    if "".join(s for _, s in writes) == target:
        return writes
    # A combining sequence straddles two reads. Coalesce the sequence at
    # its last input character before splitting the normalized output.
    out = []
    for k, s in writes:
        for c in s:
            if out and (
                unicodedata.category(c).startswith("M")
                or _text(out[-1][1] + c) != out[-1][1] + c
            ):
                out[-1] = [k, _text(out[-1][1] + c)]
            else:
                out.append([k, c])
    writes = []
    for k, s in out:
        if writes and writes[-1][0] == k:
            writes[-1][1] += s
        else:
            writes.append([k, s])
    _check(
        "".join(s for _, s in writes) == target,
        "Cannot align normalized text to audio turns",
    )
    return writes


def materialize(row, num_samples, times, eof_from):
    """Create one-based 400 ms writes and the text released at actual EOF."""
    words = row["target_words"]
    _check(
        _integer(num_samples) and num_samples > 0,
        "Expected positive 16 kHz sample count",
    )
    _check(
        len(words) == len(times) > 0
        and _integer(eof_from)
        and 0 <= eof_from <= len(times),
        "Invalid label lengths or EOF split",
    )
    parts = []
    previous = 0.0
    for word, t in zip(words, times):
        _check(
            _finite(t) and previous <= t <= row["duration"],
            "Invalid or unordered target time",
        )
        previous = t
        sample = min(num_samples, math.ceil(t * RATE - 1e-7))
        turn = max(1, (sample + HOP - 1) // HOP)
        if parts and parts[-1][0] == turn:
            parts[-1][1] += word["text"]
        else:
            parts.append([int(turn), word["text"]])
    target = _text(row["translation"].strip())
    writes = _normalize(parts, target)
    if eof_from == len(words):
        return writes, ""
    prefix = _text("".join(w["text"] for w in words[:eof_from]).lstrip())
    _check(target.startswith(prefix), "EOF split interrupts Unicode normalization")
    out = []
    remaining = len(prefix)
    for k, s in writes:
        if not remaining:
            break
        out.append([k, s[:remaining]])
        remaining -= len(out[-1][1])
    return out, target[len(prefix) :]


def size(s, src):
    if src == "en":
        return max(
            0.5,
            sum(
                1.0 if "\u3400" <= x <= "\u9fff" else 0.35 if x.isalnum() else 0.08
                for x in s
            ),
        )
    return max(0.5, sum(1.0 for x in s if not x.isspace()) / 3.0)


def brk(s):
    v = s.rstrip(" \t”\"'’）)]》")
    if v.endswith(tuple(".。?!！？:：;；")):
        return 2
    if v.endswith(tuple(",，—、")):
        return 1
    return 0


def grouped(row):
    lam, cap, load = 0.26, 4, 10.0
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
            cost = (
                best[j]
                + 1.0
                + cross
                + lam * delay / 4.0
                + max(0.0, 1.0 - amount / load) ** 2
            )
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


def replay(row, writes, num):
    assert num > 0
    # One immutable draw for each utterance, invariant to loader and training seed.
    rng = Random(
        int.from_bytes(
            sha256(("tick/skip/v1/" + row["sample_id"]).encode()).digest()[:8], "big"
        )
    )
    n = num
    masked = set()
    moved = []
    w = dict(writes)
    # Split the utterance into regions and perturb at most one interval in each.
    # Keep untouched records and tails. Never lend a subsequent source frame to an earlier position.
    freq = 45
    offset = rng.randrange(freq)
    for left in range(1 - offset, n + 1, freq):
        L = max(1, left)
        R = min(n - 1, left + freq - 3)
        if R - L < 6 or rng.random() > 0.82:
            continue
        k = rng.choice((1, 1, 2, 2, 3, 4, 5, 7))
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
    assert (
        "".join(w.get(i, "") for i in range(1, n + 1)) + row["eof_text"]
        == row["target_text"]
    )
    return w, masked, moved


def pack(row):
    """Keep the first nonempty update intact and group the rest at their last tick."""
    trajectory = row.get("trajectory", "adaptive")
    _check(trajectory in TRAJECTORIES, "Unknown trajectory")
    if trajectory in ("hibiki", "infini"):
        # These arms enter the common skip replay with precomputed chunk labels.
        return [list(item) for item in row["writes"]]
    head, *tail = row["writes"]
    result = [list(head)]
    for lo, hi in grouped(dict(row, writes=tail)):
        packet = "".join(v for _, v in tail[lo:hi])
        result.append([tail[hi - 1][0], packet])
    return result


def prepare(row, matrix, num_samples, sample_id):
    """Freeze the wording, assign times, pack updates, and simulate delayed history.

    Each block gets an action target. Text on the history path occurs only at
    nonempty releases. An intervening WRITE label need not append any text.
    The final suffix belongs to a separate source-end turn.
    """
    _check(isinstance(sample_id, str) and sample_id, "A stable clip ID is required")
    _check(row.get("sample_rate", RATE) == RATE, "Expected 16 kHz audio")
    _check(abs(num_samples / RATE - row["duration"]) <= 0.02, "Inconsistent duration")
    times, cut = compute(row, matrix)
    raw, eof = materialize(row, num_samples, times, cut)
    _check(len(raw) > 0, "No nonempty audio-synchronous groups")
    text = _text(row["translation"].strip())
    record = dict(
        source_language=LANGUAGES[row["language"]][0],
        sample_id=sample_id,
        target_text=text,
        num_samples=num_samples,
        writes=raw,
        eof_text=eof,
    )
    groups = pack(record)
    ticks = (num_samples + HOP - 1) // HOP
    emitted, skipped, moved = replay(record, dict(groups), ticks)
    update = [[t, v] for t, v in sorted(emitted.items()) if v]
    assert "".join(v for _, v in update) + eof == text
    assert not (set(t for t, _ in update) & skipped)
    actions = [
        "WRITE" if emitted.get(t) or t in skipped else "READ"
        for t in range(1, ticks + 1)
    ]
    return dict(
        support=alignment(row, matrix).tolist(),
        times=times,
        eof_from=cut,
        eof_text=eof,
        raw=raw,
        grouped=groups,
        emitted=update,
        masked=sorted(skipped),
        moves=moved,
        actions=actions,
    )
