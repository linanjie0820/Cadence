"""Boundary and coverage regressions using synthetic streams only."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from aggregate import PANELS, aggregate
from references import convert
from score import align, index, read, reviewed
from score import main as score
from vad import features, infer, labels


class TestFrames(unittest.TestCase):
    def test_labels(self):
        p = np.full(598, 0.4, dtype=np.float32)
        p[0] = np.nextafter(np.float32(0.4), np.float32(0))
        flags, y = labels(p, 96000)
        self.assertEqual(flags, [0] + [1] * 597)
        self.assertEqual(len(y), 15)
        p = np.arange(85, dtype=np.float32) / 100
        _, y = labels(p, 13840)
        self.assertEqual(len(y), 2)
        self.assertAlmostEqual(y[0], 0.19)
        self.assertAlmostEqual(y[1], 0.585)

    def test_pcm_and_batches(self):
        class Fbank:
            def extract(self, pair):
                self.pcm, self.rate = pair
                return (self,)

            def numpy(self):
                return np.zeros((1, 80), dtype=np.float32)

        front = Fbank()
        features(front, np.linspace(-1, 1, 400, dtype=np.float32))
        self.assertEqual(front.rate, 16000)
        self.assertEqual(front.pcm[[0, -1]].tolist(), [-32768, 32767])

        class Net:
            def __init__(self):
                self.sizes = []

            def run(self, names, inputs):
                n = inputs["feat"].shape[1]
                self.sizes.append(n)
                return [np.zeros((1, n, 1), dtype=np.float32)]

        model = Net()
        p = infer(model, np.zeros((30001, 80), dtype=np.float32))
        self.assertEqual(model.sizes, [30000, 1])
        self.assertEqual(len(p), 30001)

    def test_conversion(self):
        seg = [{"wav": "sample.wav", "offset": 0.4, "duration": 0.6}]
        rows = convert(seg, ["source"], ["ref"], None)
        self.assertEqual(rows[0]["segments"][0]["duration_ms"], 600)
        with self.assertRaises(ValueError):
            convert(seg, ["source"], [], None)
        with self.assertRaises(ValueError):
            convert(seg * 2, ["a", "b"], ["1", "2"], None)


@unittest.skipUnless(
    importlib.util.find_spec("omnisteval"), "Install omnisteval to test alignment"
)
class TestAlignment(unittest.TestCase):
    def example(self, text, ref, target="zh", n=16000, t=800):
        records = index(
            [
                {
                    "sample_id": "a",
                    "duration": n / 16000,
                    "events": [{"text": text, "t": t}],
                    "prediction": text,
                }
            ]
        )
        refs = index(
            [
                {
                    "sample_id": "a",
                    "segments": [
                        {
                            "offset_ms": 0,
                            "duration_ms": 1000,
                            "reference": ref,
                            "source": "source",
                        }
                    ],
                }
            ]
        )
        return records, align(records, refs, target)

    def test_eof(self):
        n = 16384005
        _, rows = self.example("你好", "你好", n=n, t=n / 16)
        self.assertIsNone(rows[0]["longyaal_ms"])
        self.assertEqual(rows[0]["ttft_ms"], n / 16)

    def test_whitespace(self):
        for text in ["hello world", "hello    world", "hello\tworld"]:
            _, rows = self.example("hello world", text, "en")
            self.assertEqual(rows[0]["longyaal_ms"], 550)

    def test_prefix_and_review(self):
        records, rows = self.example("——你好。", "你好。")
        self.assertEqual(rows[0]["prediction"], "——你好。")
        self.assertEqual(rows[0]["emission_abs_ms"], [800] * 5)
        self.assertEqual(reviewed(records, rows, "zh")[0]["ttft_ms"], 800)
        with self.assertRaises(ValueError):
            reviewed(records, [{**rows[0], "ttft_ms": 1}], "zh")
        with self.assertRaises(ValueError):
            reviewed(records, [{**rows[0], "prediction": "你好。"}], "zh")

    def test_empty(self):
        _, rows = self.example("", "你好")
        self.assertIsNone(rows[0]["longyaal_ms"])
        self.assertIsNone(rows[0]["ttft_ms"])

    def test_four_panels(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for i, name in enumerate(PANELS):
                dest = root / name
                dest.mkdir()
                text = "hello world today again" if name.endswith("en") else "你好世界"
                events = [{"t": 800, "text": text[:2]}, {"t": 950, "text": text[2:]}]
                pred = {
                    "sample_id": "a",
                    "duration": 1,
                    "prediction": text,
                    "events": events,
                }
                ref = {
                    "sample_id": "a",
                    "segments": [
                        {
                            "source": "source",
                            "reference": text,
                            "offset_ms": 0,
                            "duration_ms": 1000,
                        }
                    ],
                }
                vad = {"sample_id": "a", "flags": [1] * 98}
                for fn, obj in zip(("p", "r", "v"), (pred, ref, vad), strict=True):
                    (dest / fn).write_text(json.dumps(obj))
                with patch(
                    "sys.argv",
                    [
                        "score",
                        str(dest / "p"),
                        "--references",
                        str(dest / "r"),
                        "--vad",
                        str(dest / "v"),
                        "--target",
                        name[-2:],
                        "--save-aligned",
                        str(dest / "aligned.jsonl"),
                        "--output",
                        str(dest / "scores.json"),
                    ],
                ):
                    score()
                data = read(dest / "scores.json")[0]
                for metric in ["COMET", "BLEURT", "MetricX"]:
                    report = {
                        "segments": 1,
                        metric: float(i),
                        "aligned_sha256": data["aligned_sha256"],
                    }
                    path = dest / f"{metric}.json"
                    path.write_text(json.dumps(report))
            self.assertEqual(aggregate([root], False)[root.name]["macro"]["COMET"], 1.5)
            with self.assertRaises(ValueError):
                aggregate([root], True)
            path.write_text(json.dumps({**report, "aligned_sha256": "wrong"}))
            with self.assertRaises(ValueError):
                aggregate([root], False)
