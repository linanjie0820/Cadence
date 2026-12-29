"""Synthetic checks. Run python -m unittest trajectories.test_trajectory. No user data needed."""

import itertools
import unittest
import numpy as np
from trajectories import ref_trajectory as tr


def fixture(english=True):
    source = ["I ", "bought ", "12 ", "pens."]
    target = ["我", "买", "了", "12", "支笔。"]
    if not english:
        source, target = target, source

    def words(seq):
        p = 0
        for s in seq:
            yield dict(text=s, char_start=p, char_end=p + len(s))
            p += len(s)

    s = [dict(x, end=0.4 * (i + 1)) for i, x in enumerate(words(source))]
    t = [dict(x, scored_token_indices=[i]) for i, x in enumerate(words(target))]
    row = dict(
        language="English" if english else "Chinese",
        text="".join(source),
        translation="".join(target),
        source_words=s,
        target_words=t,
        duration=s[-1]["end"],
        sentences=[
            dict(
                source_start_char=0,
                source_end_char=sum(map(len, source)),
                token_start=0,
                token_end=len(t),
            )
        ],
    )
    # Deliberately overconfident before the number occurs. The literal floor must win.
    m = np.full((len(s) + 1, len(t)), -0.2)
    m[0] = -7.0
    return row, m


class Labels(unittest.TestCase):
    def test_literal_and_release(self):
        for en in (True, False):
            r, m = fixture(en)
            result = tr.prepare(r, m, 6400 * len(r["source_words"]), "demo")
            src = next(x["end"] for x in r["source_words"] if "12" in x["text"])
            j = next(i for i, x in enumerate(r["target_words"]) if "12" in x["text"])
            self.assertGreaterEqual(result["support"][j], src)
            self.assertTrue(np.all(np.diff(result["times"]) >= 0))
            self.assertTrue(np.all(np.array(result["times"]) >= result["support"]))
            self.assertEqual(len(result["actions"]), len(r["source_words"]))
            for stage in ["raw", "grouped", "emitted"]:
                self.assertEqual(
                    "".join(s for _, s in result[stage]) + result["eof_text"],
                    r["translation"],
                )

    def test_duplicate_times_and_malformed_matrix(self):
        r, m = fixture()
        r["source_words"][1]["end"] = r["source_words"][0]["end"]
        times, _ = tr.compute(r, m)
        self.assertTrue(set(times) <= set(v["end"] for v in r["source_words"]))
        with self.assertRaises(ValueError):
            tr.compute(r, m[:-1])
        m[0, 0] = np.nan
        with self.assertRaises(ValueError):
            tr.compute(r, m)

    def test_profile_change_and_pressure(self):
        self.assertEqual(tr._step(np.array([-0.4, -0.4, -0.4])), (1, False))
        self.assertEqual(tr._step(np.array([-6.0, -6.0, -0.3, -0.3])), (2, True))
        t = tr.schedule([1, 1, 1, 6], [1, 1, 1, 1], 0.5)
        self.assertEqual(t[0], 1)
        self.assertLess(t[2] - t[1], t[1] - t[0])
        self.assertEqual(t[-1], 6)

    def test_dynamic_program_against_enumeration(self):
        rng = np.random.default_rng(42)
        for n, m in itertools.product(range(1, 6), repeat=2):
            times = np.arange(1, n + 1) * 0.4
            curve = -rng.uniform(0.2, 6, (n + 1, m))
            anchors = rng.integers(0, n, size=m)
            floor = {m // 2: times[n // 2]}
            chosen = tr.solve(
                times, curve, anchors, [(i, i + 1) for i in range(m)], floor
            )

            def energy(path):
                total = 0.0
                for j, i in enumerate(path):
                    if times[i] < floor.get(j, 0.0):
                        return float("inf")
                    d = times[i] - times[anchors[j]]
                    f = curve[-1, j]
                    c = np.clip((f - curve[0, j]) / 3, 0, 1) * np.clip(
                        1.25 + f / 4, 0, 1
                    )
                    total += 0.27 * max(d, 0) + (0.34 + 0.94 * c) * np.clip(-d, 0, 4)
                    total += (0.23 + 0.8 * c) * np.clip(f - curve[i + 1, j] - 0.8, 0, 3)
                return total

            idx = np.searchsorted(times, chosen)
            opt = min(map(energy, itertools.combinations_with_replacement(range(n), m)))
            self.assertAlmostEqual(energy(idx), opt, places=10)

    def test_recovery(self):
        raw = [[i, "x"] for i in range(2, 182, 2)]
        r = dict(
            source_language="en",
            sample_id="example",
            target_text="x" * len(raw),
            writes=raw,
            eof_text="",
        )
        plan = tr.pack(r)
        self.assertEqual(plan[0], raw[0])
        out, labels, moves = tr.replay(r, dict(plan), 181)
        self.assertEqual((out, labels, moves), tr.replay(r, dict(plan), 181))
        self.assertGreater(len(moves), 0)
        self.assertEqual(
            "".join(out.get(i, "") for i in range(1, 182)), r["target_text"]
        )
        for start, end in moves:
            self.assertTrue(all(i in labels and not out[i] for i in range(start, end)))
            self.assertTrue(out[end])
