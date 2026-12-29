"""Small CPU fixtures for the speech preparation stages."""

from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from trajectories.audio import aligned_words, transcribe, vad_clips, wenet_clips
from trajectories.prepare import convert


def alignment(language, text, tokens):
    stamps = [
        SimpleNamespace(text=s, start_time=i / 2, end_time=(i + 1) / 2)
        for i, s in enumerate(tokens)
    ]
    return SimpleNamespace(text=text, language=language, time_stamps=stamps)


class Audio(unittest.TestCase):
    def test_vad_limits(self):
        spans = [(0, 20), (25, 45), (46, 64), (64, 65), (71, 136)]
        clips = list(vad_clips("demo", spans))
        self.assertEqual(
            [(a / 16000, b / 16000) for _, a, b in clips],
            [(0, 64), (64, 65), (71, 135), (135, 136)],
        )
        with self.assertRaises(ValueError):
            list(vad_clips("demo", [(0, 2), (1, 3)]))

    def test_wenet_boundary_and_punctuation(self):
        segments = [
            dict(
                sid=str(i),
                begin_time=i * 2,
                end_time=i * 2 + 2,
                subsets=["L"],
                confidence=p,
                text="中文",
            )
            for i, p in enumerate([0.95, 0.94, 0.96, 1.0])
        ]
        clips = list(wenet_clips("demo", segments, 8 * 16000))
        self.assertEqual(clips, [("demo:0:0", 0, 32000), ("demo:2:3", 64000, 128000)])
        result = alignment("Chinese", "你好，世界！", "你好世界")
        words = aligned_words(result, "Chinese", 2)
        self.assertEqual([w["text"] for w in words], ["你", "好，", "世", "界！"])
        result.time_stamps[1].end_time = 2.1
        with self.assertRaises(ValueError):
            aligned_words(result, "Chinese", 2)

    def test_recording_to_manifest(self):
        class AudioFile:
            channels, samplerate, subtype, format = 1, 16000, "PCM_16", "WAV"

            def __len__(self):
                return 12 * 16000

            def seek(self, start):
                self.position = start

            def read(self, n, dtype):
                return np.arange(self.position, self.position + n, dtype=dtype)

        soundfile = SimpleNamespace(SoundFile=lambda path: nullcontext(AudioFile()))
        vad = SimpleNamespace(
            detect=lambda path: ({"timestamps": [[1, 3], [10, 12]]}, None)
        )
        result = alignment(
            "English", "Here is the book.", ["Here", "is", "the", "book"]
        )
        starts = []

        def decode(audio, language, return_time_stamps):
            wave, rate = audio[0]
            self.assertEqual(
                (len(wave), rate, language, return_time_stamps),
                (32000, 16000, "English", True),
            )
            starts.append(wave[0])
            return [result]

        model = SimpleNamespace(transcribe=decode)
        with (
            TemporaryDirectory() as tmp,
            patch.dict("sys.modules", {"soundfile": soundfile}),
        ):
            source = Path(tmp) / "recordings.jsonl"
            target = Path(tmp) / "out" / "aligned.jsonl"
            record = dict(sample_id="a", language="English", audio_path="a.wav")
            source.write_text(json.dumps(record) + "\n", encoding="utf8")
            count = convert(
                source,
                target,
                lambda row: transcribe(row, target.parent, vad, model, None),
                many=True,
            )
            self.assertEqual(count, 2)
            clip = dict(
                sample_id="x",
                recording_id="a",
                source_language="en",
                audio_path="a.wav",
                start_sample=3 * 16000,
                num_samples=32000,
            )
            (item,) = transcribe(clip, source.parent, None, model, None)
            self.assertEqual(
                (item["sample_id"], item["recording_id"], item["start_sample"]),
                ("x", "a", 48000),
            )
            self.assertEqual(starts.pop(), 48000)
            rows = list(map(json.loads, target.read_text(encoding="utf8").splitlines()))
            self.assertEqual(starts, [16000, 160000])
            self.assertEqual([r["start_sample"] for r in rows], starts)
            self.assertEqual(rows[0]["timestamps"][-1]["text"], "book.")
            self.assertEqual(rows[1]["sample_id"], "a_000001")
            self.assertEqual(
                (target.parent / rows[0]["audio_path"]).resolve(),
                source.parent.resolve() / "a.wav",
            )
