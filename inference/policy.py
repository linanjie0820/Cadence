"""Small CPU reference for the decision rules.

Model outputs (log odds, speech evidence and candidate scores) are inputs.
Only benefit_targets uses later tokens. It is for supervision, never decoding.
Run this file for deterministic boundary and accounting checks.
"""

import math

BIASES = (2.0, 0.5, -0.25, -0.875, -1.3125)


def active(frame_probabilities):
    return sum(p >= 0.5 for p in frame_probabilities) >= 8


def admit(flags, onset_score):
    """Opening condition, called until the first admitted speech chunk."""
    return bool(flags and flags[-1] and (onset_score >= 0.90 or sum(flags[-4:]) >= 3))


class Gate:
    """Call for successive 400 ms chunks after speech admission."""

    def __init__(self, bias=0.0):
        self.bias = bias
        self.reset()

    def reset(self):
        self.count = 0
        self.previous_active = False
        self.mass = 0.0
        self.credit = 0.0

    def step(self, write_log_odds, is_active, seen):
        """Return (write, current_bias, probability). 'seen' selects the later-write rule."""
        self.count += int(is_active)
        b = self.bias
        if is_active or self.previous_active:
            b += max(0.0, -b) * max(0.0, min(1.0, (self.count - 12) / 4))
            b += max(0.0, 3.0 - b) * max(0.0, min(1.0, (self.count - 16) / 4))
        self.previous_active = is_active
        p = 1 / (1 + math.exp(max(-80.0, min(80.0, -write_log_odds - b))))
        self.mass = p + 0.68 * (1 - p) * self.mass
        self.credit = max(0.0, self.credit + p - 0.08) if seen else 0.0
        if seen:
            write = p > 0.5 or (self.credit >= 0.70 and p > 0.08)
        else:
            write = self.mass > 0.46
        write = write or (is_active and self.count >= 20)
        if write:
            self.reset()
        return write, b, p


def benefit(left, right, size, match, remainder):
    """Supervised value of displaying one eligible candidate.

    left and right count source chunks on either side of the candidate inside
    a gap. size counts its alphanumeric characters. 'match' refers to the
    next original first token. 'remainder' requires subsequent visible content
    in that write before the source ends.
    """
    assert left > 0 and right > 0
    if not (match and remainder):
        return 0.0
    n = left + right

    def saved(d):
        return max(0, n - d) - max(0, left - d) - max(0, right - d)

    split = n > 6 and max(left, right) <= 6
    timing = 0.70 * int(split) + 0.13 * min(saved(6), 3) + 0.06 * min(saved(4), 3)
    head = 0.04 * min(size, 3) + 0.035 * min(right, 4)
    return timing + head


def benefit_targets(eligible):
    """Return targets for match, immediate value, and best remaining value.

    Input items are (left, right, size, match, remainder) for eligible
    candidates in time order, from one span. The last reserve is zero.
    """
    best = 0.0
    labels = []
    for item in reversed(eligible):
        b = benefit(*item)
        labels.append((bool(item[3]), b, best))
        best = max(best, b)
    return labels[::-1]


def release(match_probability, immediate, later):
    return match_probability >= 0.60 and immediate - later - (1 - match_probability) > 0.08


if __name__ == "__main__":
    assert active([0.5] * 8) and not active([0.5] * 7 + [0.49] * 31)
    assert not admit([True, False, False, True], 0.89)
    assert admit([True, True, False, True], 0.10) and admit([True], 0.9)
    g = Gate(-1.0)
    for k in range(1, 21):
        write, b, p = g.step(-40.0, True, True)
        if k in (12, 13, 16, 17, 20):
            assert b == {12: -1.0, 13: -0.75, 16: 0.0, 17: 0.75, 20: 3.0}[k]
        assert write == (k == 20)
    assert g.count == 0
    assert g.step(10.0, True, False)[0]
    assert not benefit(3, 5, 2, False, True)
    assert not benefit(3, 5, 2, True, False)
    t = benefit_targets([(2, 6, 1, False, True), (3, 5, 2, True, True)])
    assert t[0][2] == t[1][1] > 0 and t[1][2] == 0
    assert release(1.0, 0.25, 0.1) and not release(0.55, 1.0, 0.0)
    print("Decision checks passed.")
