"""CPU invariants for the five trajectory treatments and native prefix boundaries."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from trajectories import hibiki, infini, ref_trajectory as tr, teacher
from trajectories.prepare import prepare, training_row
from trajectories.test_trajectory import fixture


def scored(english=True):
    row, scores = fixture(english)
    row.update(
        prefix_scores=scores.tolist(),
        num_samples=len(row["source_words"]) * 6400,
        sample_id="clip",
        audio_path="clip.wav",
    )
    return row


class Treatments(unittest.TestCase):
    def test_paired_schedules(self):
        rng = np.random.default_rng(42)
        seen = set()
        for _ in range(18):
            row, matrix = fixture()
            matrix[:] = rng.uniform(-8.0, 0.0, matrix.shape)
            ready = tr.alignment(row, matrix)
            direct, cut = tr.compute(row, matrix, "direct")
            np.testing.assert_array_equal(direct, ready)
            adaptive, base_cut = tr.compute(row, matrix)
            fixed, alt_cut = tr.compute(row, matrix, "fixed")
            self.assertEqual((cut, cut), (base_cut, alt_cut))
            self.assertTrue(np.all(np.array(fixed) >= ready))
            if fixed != adaptive:
                seen.add("different")
            if cut < len(ready):
                seen.add("tail")
        self.assertIn("tail", seen)
        # A dense source clock distinguishes the two rates after projection.
        row, _ = fixture()
        row["text"] = "a" * 40
        row["source_words"] = [
            dict(char_start=i, char_end=i + 1, end=0.04 * (i + 1)) for i in range(40)
        ]
        row["sentences"][0]["source_end_char"] = 40
        matrix = np.full((41, 5), -0.2)
        matrix[:4] = -8.0
        self.assertNotEqual(
            tr.compute(row, matrix, "fixed")[0], tr.compute(row, matrix, "adaptive")[0]
        )
        np.testing.assert_allclose(
            tr.schedule([1, 1, 1, 6], [1, 1, 1, 1], 0.5, catchup=0), [1, 1.5, 2, 6]
        )

    def test_hibiki(self):
        self.assertEqual(hibiki.smooth_peaks([1, 2, 9, 4, 5]), [1, 2, 3, 4, 5])
        self.assertEqual(hibiki.smooth_peaks([1, 2, 9, 9, 5]), [1, 2, 9, 9, 5])
        row = scored(False)
        # At exactly 2 s the write is visible. Later words use the final turn.
        writes, eof = hibiki.word_turns(row, 32000, [2.0, 2.01, 2.5, 3.0])
        self.assertEqual(writes, [[5, "I "]])
        self.assertEqual(eof, "bought 12 pens.")
        for english in (True, False):
            x = training_row(scored(english), Path("."), "hibiki")
            self.assertEqual(tr.pack(x), [])
            self.assertEqual(x["eof_text"], x["target_text"])
            self.assertEqual(tr.replay(x, {}, 5), ({}, set(), []))

    def test_skip_grouping_only_for_precomputed_chunks(self):
        row = dict(
            source_language="zh", writes=[[1, "one"], [2, " two"], [3, " three"]]
        )
        for style in tr.TRAJECTORIES:
            plan = tr.pack(dict(row, trajectory=style))
            self.assertEqual(len(plan), 3 if style in ("infini", "hibiki") else 2)
            self.assertEqual(plan[0], row["writes"][0])

    def test_infini(self):
        self.assertEqual(
            infini.monotone_links([(1, 0), (0, 0), (3, 2), (2, 3)], 5, 6),
            [1, 3, 3, 3, 4, 4],
        )
        rng = np.random.default_rng(2026)
        for _ in range(60):
            n, p = map(int, rng.integers(1, 30, size=2))
            links = set(zip(rng.integers(n, size=15), rng.integers(p, size=15)))
            # A source prefix can release through the latest fully licensed target anchor.
            released = []
            for i in range(n):
                bound = -1
                last = -1
                for j in range(p):
                    hits = [x for x, y in links if y == j]
                    if j == p - 1:
                        hits.append(n - 1)
                    if hits:
                        last = max(last, max(hits))
                        if last <= i:
                            bound = j
                released.extend([i] * (bound + 1 - len(released)))
            self.assertEqual(infini.monotone_links(links, n, p), released)
            raw = ["x" if i % 3 else "" for i in range(n)]
            writes = [[i + 1, v] for i, v in enumerate(raw) if v]
            for m in range(1, 13):
                expected = [
                    [min(i + m, n), "".join(raw[i : i + m])]
                    for i in range(0, n, m)
                    if any(raw[i : i + m])
                ]
                self.assertEqual(infini.merge_chunks(writes, m, n), expected)

    def test_infini_sentence_and_group_boundaries(self):
        row = scored(False)
        row["sentences"] = [
            dict(source_start_char=a, source_end_char=b, token_start=l, token_end=h)
            for a, b, l, h in [(0, 2, 0, 2), (2, len(row["text"]), 2, 4)]
        ]
        self.assertEqual(list(infini.sentence_bounds(row)), [(2, 2), (5, 4)])
        pairs = []

        def segment(src, tgt):
            pairs.append((src, tgt))
            return [0, len(src) - 1]

        aligner = SimpleNamespace(segment=segment)
        labels = training_row(row, Path("."), "infini", aligner=aligner, multiplier=2)
        self.assertEqual(pairs[0], (["我", "买"], ["I", "bought"]))
        self.assertEqual(labels["writes"], [[2, "I bought "], [4, "12"], [5, " pens."]])
        self.assertEqual(labels["eof_text"], "")
        self.assertEqual(labels["infini_multiplier"], 2)
        self.assertEqual(
            infini.source_groups(["it", "'s", " done."], "en"),
            (["it's", "done."], [1, 2]),
        )

    def test_infini_plan(self):
        order = np.random.default_rng(7).permutation(101)
        plan = infini.pair_multipliers(order)
        np.testing.assert_array_equal(
            plan[order][::2], np.random.RandomState(42).randint(1, 13, 51)
        )
        np.testing.assert_array_equal(plan[order][1::2], plan[order][:-1:2])

    def test_every_manifest(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "scores.jsonl"
            source.write_text(json.dumps(scored(False)) + "\n", encoding="utf-8")
            with (
                patch.object(infini, "schedule", return_value=[3]),
                patch.object(infini, "Aligner") as cls,
            ):
                cls.return_value.segment.return_value = [0, 1, 2, 4]
                for style in tr.TRAJECTORIES:
                    dest = Path(tmp) / (style + ".jsonl")
                    prepare(
                        source, dest, style, labse="test" if style == "infini" else None
                    )
                    item = json.loads(dest.read_text(encoding="utf-8"))
                    self.assertEqual(item["trajectory"], style)
                    self.assertEqual(
                        "".join(text for _, text in tr.pack(item)) + item["eof_text"],
                        "I bought 12 pens.",
                    )


class InputChecks(unittest.TestCase):
    def test_bad_boundaries(self):
        for mutate in [
            lambda r: r["source_words"][0].update(char_end=10),
            lambda r: r["source_words"][1].update(char_start=4),
            lambda r: r["sentences"][0].update(source_start_char=2),
            lambda r: r["sentences"][0].update(source_end_char=2),
            lambda r: r["sentences"][0].update(token_end=7),
            lambda r: r["target_words"][0].update(scored_token_indices=[1]),
        ]:
            row = scored()
            mutate(row)
            with self.assertRaises(ValueError):
                tr.validate_structure(row)

    def test_special_ids_and_unit_boundaries(self):
        tok = SimpleNamespace(
            eos_token_id=40, all_special_ids=[41], decode=lambda *args, **kwargs: "ab"
        )
        row = dict(
            target_ids=[5, 6],
            translation="ab",
            target_words=[
                dict(text="a", scored_token_indices=[0]),
                dict(text="b", scored_token_indices=[1]),
            ],
        )
        pieces = SimpleNamespace(vocab={5, 6}, get={5: b"a", 6: b"b"}.get)
        teacher.check_ids(row, tok, {42}, pieces)
        for stop in (40, 41, 42):
            with self.assertRaises(ValueError):
                teacher.check_ids(dict(row, target_ids=[5, stop]), tok, {42})
        with self.assertRaises(ValueError):
            teacher.check_ids(dict(row, target_ids=[6, 5]), tok, {42}, pieces)


class PairedManifests(unittest.TestCase):
    def test_sampled_text_and_reordered_rows(self):
        from trajectories.audit import audit
        from trajectories.pair import export

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidates = root / "original.jsonl"
            src = root / "scores.jsonl"
            rows = [
                dict(scored(), sample_id=k, recording_id="recording")
                for k in ("b", "a")
            ]
            src.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf8"
            )
            candidates.write_text(
                "".join(
                    json.dumps(dict(row, translation=row["sample_id"] + " sampled"))
                    + "\n"
                    for row in reversed(rows)
                ),
                encoding="utf8",
            )
            paths = []
            for style in ("adaptive", "direct", "fixed", "hibiki"):
                path = root / (style + ".jsonl")
                prepare(src, path, style)
                paths.append(path)
            report = audit(paths)
            self.assertEqual(report["hibiki"]["eof_only"], 2)
            offline = root / "offline.jsonl"
            export(candidates, paths[0], offline)
            paired = list(
                map(json.loads, offline.read_text(encoding="utf8").splitlines())
            )
            self.assertEqual(
                [r["target_text"] for r in paired], ["b sampled", "a sampled"]
            )
            self.assertTrue(
                all(
                    "writes" not in r and r["recording_id"] == "recording"
                    for r in paired
                )
            )
            paths[-1].write_text("", encoding="utf8")
            with self.assertRaises(ValueError):
                audit(paths)
