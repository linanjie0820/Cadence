"""Predict the benefit of committing one early token from a temporary joint view."""

import gzip
import json
import math
from pathlib import Path
from .policy import release


def sigmoid(x, limit=40):
    return 1.0 / (1.0 + math.exp(min(limit, max(-limit, -x))))


def bounded(x, bound):
    return max(-bound, min(x, bound))


def describe(age, raw, joint, word, following):
    """raw, joint are the two five-tuples in the token probe. None denotes an end marker."""
    assert len(raw) == len(joint) == 5
    count = sum(ch.isalnum() for ch in word)
    split = bool(
        word
        and following
        and word[-1].isascii()
        and word[-1].isalpha()
        and following[0].isascii()
        and following[0].isalpha()
    )
    return dict(
        age=age,
        raw=raw,
        joint=joint,
        size=count,
        valid=(count > 0 and "\ufffd" not in word),
        digit=any(ch.isdigit() for ch in word),
        alpha=any(ch.isalpha() for ch in word),
        cjk=any("\u3400" <= ch <= "\u9fff" for ch in word),
        whole=not split,
        start=bool(word and word[0].isspace()),
        end=following is None,
    )


def eligible(source, preview):
    assert source in ("en", "zh")
    return bool(
        preview
        and preview["valid"]
        and preview["alpha"]
        and not preview["digit"]
        and preview["whole"]
        and bool(preview["cjk"]) == (source == "en")
    )


class History:
    """Update on each READ that has no outstanding published token."""

    def __init__(self, source):
        assert source in ("en", "zh")
        self.source = source
        self.reset()

    def reset(self):
        self.recent = []
        self.run = 0
        self.mass = self.credit = self.smooth = 0.0

    def features(self, current, odds, elapsed):
        """Use unshifted rounded odds. elapsed counts blocks since alphanumeric output."""
        q = sigmoid(-odds)
        self.mass = 0.68 * self.mass * (1.0 - q) + q
        self.credit = max(0.0, self.credit + q - 0.08)
        self.smooth = 0.85 * self.smooth + 0.15 * q
        recent = self.recent
        self.recent = recent[-3:] + [(current, q)]
        previous, q1 = recent[-1] if recent else (None, 0.0)
        if current is None:
            self.run = 0
            return None
        word, u, gap, stop, concentration = current["joint"]
        other, v, gap_c, stop_c, conc_c = current["raw"]
        both = word == other
        again = bool(previous and word == previous["joint"][0])
        prior_c = bool(previous and word == previous["raw"][0])
        self.run = min(6, self.run + 1) if again else 1
        p, c = math.exp(u), math.exp(v)
        size = current["size"]
        age = current["age"]
        end = current["end"]
        row = [
            self.source == "en",
            both,
            again,
            prior_c,
            self.run,
            p,
            bounded(u, 6),
            bounded(gap, 8),
            bounded(stop, 9),
            bounded(concentration, 8),
            c,
            bounded(v, 6),
            bounded(gap_c, 8),
            bounded(stop_c, 9),
            bounded(conc_c, 8),
            p * both,
            c * both,
            p * again,
            again and both,
            again and prior_c and both,
            current["start"],
            end,
            min(size, 8),
            size >= 2,
            min(elapsed, 12),
            math.log1p(elapsed),
            min(age, 10),
            elapsed != age,
            q,
            bounded(odds, 7),
            q1,
            self.mass,
            self.credit,
            p * q,
            p * end,
            min(elapsed, 12) * p,
            bounded(u - v, 5),
            math.exp(previous["joint"][1]) if again else 0.0,
            again * min(elapsed, 12),
            current["cjk"] * p,
            min(size, 6),
            current["valid"],
            current["alpha"],
            current["digit"],
            current["whole"],
            current["cjk"],
            end and current["whole"],
            min(elapsed, 18),
            min(age, 16),
            self.smooth,
            q - self.smooth,
            max([r for _, r in recent], default=0.0),
            sum(r for _, r in recent),
            abs(c - p),
        ]

        def signed(old, view):
            if not old:
                return 0.0
            token, score = old[view][:2]
            return (1 if word == token else -1) * math.exp(score)

        for lag in (1, 2, 3):
            earlier, post = recent[-lag] if lag <= len(recent) else (None, 0.0)
            score = signed(earlier, "joint")
            row.extend(
                [
                    post,
                    q - post,
                    score,
                    signed(earlier, "raw"),
                    p - score,
                    bool(earlier and earlier["end"]),
                    bool(earlier and earlier["valid"]),
                ]
            )
        assert len(row) == 75 and all(math.isfinite(z) for z in row)
        return list(map(float, row))


def load_parameters(path):
    """Read the external JSON ensemble, optionally gzip-compressed."""
    open_file = gzip.open if Path(path).suffix == ".gz" else open
    with open_file(path, "rt", encoding="utf8") as f:
        obj = json.load(f)
    params = obj.get("models", obj)
    if not {"agree", "reward", "future"}.issubset(params):
        raise ValueError("Expected agreement, immediate and future benefit trees")
    return params


def tree_ensemble(spec, features):
    value, trees = spec
    assert len(trees) == 85
    for tree in trees:
        node = tree[0]
        while len(node) > 1:
            k, split, left, right = node
            node = tree[left if features[k] <= split else right]
        value += node[0]
    return value


def forecast(models, features):
    assert len(features) == 75
    p, b, f = [tree_ensemble(models[name], features) for name in ["agree", "reward", "future"]]
    return sigmoid(p), max(0.0, b), max(0.0, f)


def decide(models, history, current, read_log_odds, elapsed):
    """Call once per READ without a pending token, including steps with no candidate.

    A caller withholds the candidate before the first lexical write, when
    fewer than two chunks have arrived in the span or cache room is insufficient.
    Supply None in that case. Reset history on WRITE or end of source.
    """
    features = history.features(current, round(read_log_odds, 6), elapsed)
    if not eligible(history.source, current):
        return None
    scores = forecast(models, features)
    return scores, release(*scores)
