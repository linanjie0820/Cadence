"""Run with python -m unittest discover -s evaluation."""

import importlib.util
import unittest
from pathlib import Path

from quality import metricx_scores
from score import align, index, read, segment_scores, timing, units

EXAMPLE = Path(__file__).with_name("example")


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        self.record = read(EXAMPLE / "events.jsonl")[0]

    def test_continuity(self):
        scores = timing(self.record, [1] * 598)
        self.assertEqual(scores["updates"], 2)
        self.assertEqual(scores["GapP95_s"], 3.2)
        self.assertEqual(scores["RTF"], 0.25)
        self.assertAlmostEqual(scores["PWR_pct"], 100 * 80 / 598)

    def test_boundaries(self):
        # Centres through 2412.5 ms belong to the first wait (241 frames).
        rec = dict(self.record, events=[{"text": "x", "t": 2412.5}], prediction="x")
        scores = timing(rec, [1] * 241 + [0] * 357)
        self.assertIsNone(scores["GapP95_s"])
        self.assertAlmostEqual(scores["PWR_pct"], 100 / 241)
        self.assertIsNone(timing(rec, [0] * 598)["PWR_pct"])
        with self.assertRaises(ValueError):
            timing(rec, [1] * 599)

    def test_terminal_wait(self):
        rec = dict(self.record, events=[], prediction="")
        self.assertAlmostEqual(timing(rec, [1] * 598)["PWR_pct"], 100 * 358 / 598)

    def test_invalid_events(self):
        with self.assertRaises(ValueError):
            timing(dict(self.record, prediction="mismatch"))
        with self.assertRaises(ValueError):
            timing(
                dict(
                    self.record,
                    events=[{"t": 20, "text": "a"}, {"t": 10, "text": "b"}],
                    prediction="ab",
                )
            )

    def test_split_word(self):
        rec = {
            "events": [{"t": 50, "text": "a sho"}, {"t": 100, "text": "w"}],
            "prediction": "a show",
        }
        self.assertEqual(units(rec, "en"), [("a", 50), ("show", 100)])

    def test_metricx(self):
        with self.assertRaises(ValueError):
            list(metricx_scores([{"source": "a"}], [{"source": "b", "prediction": 2}]))

    def test_alignment(self):
        if importlib.util.find_spec("omnisteval") is None:
            self.skipTest("Install omnisteval to test alignment")
        refs = index(read(EXAMPLE / "refs.jsonl"))
        rows = align(index([self.record]), refs, "zh")
        scores = segment_scores(rows, "zh")
        self.assertAlmostEqual(scores["BLEU"], 100)
        self.assertEqual(scores["TTFT_s"], 0.8)
        self.assertEqual(scores["LongYAAL_n"], 1)
        self.assertAlmostEqual(scores["LongYAAL_s"], 0.75)


if __name__ == "__main__":
    unittest.main()
