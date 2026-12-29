"""CPU checks of JSONL conversion and the forced-history scorer's interface."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from trajectories import example, generation, scoring, teacher
from trajectories.prepare import prepare
from trajectories.ref_trajectory import pack
from trajectories.selection import screen
from trajectories.test_trajectory import fixture


class Manifest(unittest.TestCase):
    def test_figure(self):
        out = example.construct(
            [0.2, 0.56, 0.88, 1.04, 1.32, 1.96, 2.32, 2.88, 3.08, 3.36, 4.0]
        )
        self.assertEqual(
            out["writes"],
            [
                [4, "The book"],
                [6, " I bought yesterday"],
                [10, " finally arrived this morning."],
            ],
        )

    def test_both_directions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "scores.jsonl"
            target = root / "data" / "train.jsonl"
            np.save(root / "prefix.npy", fixture(False)[1])
            with source.open("w", encoding="utf-8") as f:
                for english in (True, False):
                    row, matrix = fixture(english)
                    row.update(
                        sample_id=str(english),
                        audio_path="a.wav",
                        start_sample=234,
                        num_samples=len(row["source_words"]) * 6400,
                        prefix_scores=matrix.tolist() if english else "prefix.npy",
                    )
                    print(json.dumps(row), file=f)
            self.assertEqual(prepare(source, target), 2)
            rows = list(
                map(json.loads, target.read_text(encoding="utf-8").splitlines())
            )
            self.assertEqual([r["source_language"] for r in rows], ["en", "zh"])
            self.assertEqual([r["target_language"] for r in rows], ["zh", "en"])
            for r in rows:
                self.assertEqual(
                    (target.parent / r["audio_path"]).resolve(),
                    root.resolve() / "a.wav",
                )
                self.assertEqual(r["start_sample"], 234)
                self.assertEqual(r["sample_rate"], 16000)
                self.assertEqual(
                    "".join(s for _, s in pack(r)) + r["eof_text"], r["target_text"]
                )
            # A repeated ID should never leave a half-written manifest.
            previous = target.read_bytes()
            with source.open("a", encoding="utf-8") as f:
                print(json.dumps(row), file=f)
            with self.assertRaisesRegex(ValueError, "scores.jsonl:3"):
                prepare(source, target)
            self.assertEqual(target.read_bytes(), previous)

    def test_candidate_guard(self):
        self.assertEqual(
            screen("zh2en", "I bought 12 pens.", "I bought 13 pens."), "numbers"
        )
        self.assertEqual(screen("en2zh", "今天是晴天。", "今天晴朗。"), "")


class ForcedHistory(unittest.TestCase):
    def test_summed_native_logprobs(self):
        # One connector token conditions the next sentence without contributing to a score.
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return messages[0]["content"].split("\n\n")[-1]

            def encode(self, source, **kwargs):
                return [99] + list(source.encode())

        class Logprobs:
            def __init__(self, prompt):
                self.token_ids = prompt
                self.logprobs = [0.0] * (len(prompt) - 4) + [-1.0, -2.0, -10.0, -3.0]

            def __len__(self):
                return len(self.token_ids)

        prompts = []

        def generate(requests, *args, **kwargs):
            for request in requests:
                p = request["prompt_token_ids"]
                prompts.append(p)
                yield SimpleNamespace(prompt_token_ids=p, prompt_logprobs=Logprobs(p))

        row = dict(
            text="hi",
            target_ids=[21, 22, 23, 24],
            source_words=[dict(char_end=1, end=0.4), dict(char_end=2, end=0.8)],
            target_words=[
                dict(scored_token_indices=[0, 1]),
                dict(scored_token_indices=[3]),
            ],
        )
        result, scores = scoring.score(
            SimpleNamespace(generate=generate), Tokenizer(), row, "en2zh", None
        )
        self.assertEqual(
            prompts, [p + row["target_ids"] for p in ([99], [99, 104], [99, 104, 105])]
        )
        np.testing.assert_array_equal(scores, [[-3.0, -3.0]] * 3)
        self.assertEqual(result["target_words"][0]["peak_source_index"], 1)

    def test_coalesced_boundaries_and_connector(self):
        # A teacher token spans two lexical words. The next unit starts with an
        # inserted connector, whose ID conditions the translation but is unscored.
        text = "你好 世界"
        words = [
            dict(text="你", lexical_text="你", char_end=1),
            dict(text="好", lexical_text="好", char_end=2),
            dict(text=" 世界", lexical_text="世界", char_end=5),
        ]
        tok = SimpleNamespace(decode=lambda ids, **kwargs: text)
        pieces = {11: "你好".encode(), 12: b" ", 13: "世界".encode()}
        segmenter = SimpleNamespace(words=lambda *_: words)
        ids = [11, 12, 13]
        units = generation.target_words(tok, pieces, segmenter, "zh", text, ids, {1})
        self.assertEqual([u["scored_token_indices"] for u in units], [[0], [2]])
        self.assertEqual(units[0]["lexical_words"], ["你", "好"])
        row = dict(
            target_ids=ids,
            translation=text,
            target_words=units,
            connector_token_indices=[1],
        )
        teacher.check_ids(row, tok)
        with self.assertRaises(ValueError):
            teacher.check_ids(dict(row, connector_token_indices=[]), tok)

    def test_timestamp_projection(self):
        row = dict(
            text="It works.",
            duration=1.5,
            timestamps=[
                dict(text="It", start=0.1, end=0.3),
                dict(text="works", start=0.5, end=1.0),
                dict(text=".", start=1.0, end=1.1),
            ],
        )
        seg = SimpleNamespace(
            words=lambda *_: [
                dict(char_start=0, char_end=2),
                dict(char_start=2, char_end=9),
            ]
        )
        words = generation.source_words(row, seg, "en")
        self.assertEqual(
            [(w["start"], w["end"]) for w in words], [(0.1, 0.3), (0.5, 1.1)]
        )
        with self.assertRaises(scoring.Reject):
            generation.source_words(dict(row, text="It worked."), seg, "en")
