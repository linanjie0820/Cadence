"""Timing checks do not need torch or recordings."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from inference.benchmark import LEVELS, aggregate, inputs, order, summarize


class TimingTests(unittest.TestCase):
    def test_paired_stats(self):
        off = [
            dict(subset="x", sample_id=k, duration=d, processing_s=p)
            for k, d, p in [("a", 10, 4), ("b", 20, 6)]
        ]
        on = [dict(r, processing_s=r["processing_s"] * 1.2) for r in off]
        stats = summarize(dict(off=off, write=on))
        self.assertAlmostEqual(stats["off"]["aggregate_rtf"], 1 / 3)
        self.assertAlmostEqual(stats["write"]["max_rtf"], 0.48)
        self.assertAlmostEqual(stats["overhead_pct"], 20)
        self.assertEqual(order(0), order(1)[::-1])
        self.assertEqual(len(LEVELS), 5)
        with self.assertRaises(ValueError):
            summarize(dict(off=off, write=on[::-1]))
        with self.assertRaises(ValueError):
            aggregate([dict(off[0], duration=0)])

    def test_coverage(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "bench.jsonl"
            row = json.dumps(
                dict(source_language="en", subset="mcif_en2zh", sample_id="a", audio_path="a.wav")
            )
            p.with_name("a.wav").touch()
            p.write_text(row + "\n", encoding="utf8")
            self.assertEqual(len(inputs(p, True, True)), 1)
            with self.assertRaises(ValueError):
                inputs(p, True, False)
            p.write_text((row + "\n") * 2, encoding="utf8")
            with self.assertRaises(ValueError):
                inputs(p, True, True)
