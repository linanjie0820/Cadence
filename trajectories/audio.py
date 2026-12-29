"""Segment recordings and produce aligned transcripts for trajectories.teacher."""

import argparse
import json
import os
from pathlib import Path
import re
import sys

from trajectories.prepare import convert
from trajectories.punctuation import restore_timestamp_punctuation
from trajectories.ref_trajectory import LANGUAGES, RATE


def vad_clips(recording, spans):
    """Merge on the sample clock, retaining all internal pauses."""
    previous, left, right = 0, None, None
    limit = 64 * RATE
    index = 0
    for a, b in spans:
        start, end = round(float(a) * RATE), round(float(b) * RATE)
        if not previous <= start < end:
            raise ValueError("Invalid, overlapping or unordered VAD spans")
        previous = end
        while start < end:
            stop = min(start + limit, end)
            if left is not None and (start - right > 5 * RATE or stop - left > limit):
                yield f"{recording}_{index:06d}", left, right
                index += 1
                left = None
            if left is None:
                left = start
            right = start = stop
    if left is not None:
        yield f"{recording}_{index:06d}", left, right


def wenet_clips(recording, segments, frames):
    """Use WenetSpeech high-confidence L segments. A rejection breaks the merge."""
    seen = set()
    previous = -1
    group = []
    for segment in sorted(segments, key=lambda item: item["begin_time"]):
        sid = segment["sid"]
        start = round(segment["begin_time"] * 1000)
        end = round(segment["end_time"] * 1000)
        valid = 0 <= start < end <= round(frames / 16)
        accepted = (
            valid
            and sid not in seen
            and start >= previous
            and end - start <= 64000
            and "L" in (segment.get("subsets") or [])
            and segment.get("confidence", 0) >= 0.95
            and segment.get("text", "").strip()
        )
        if group and (
            not accepted or start - group[-1][2] > 5000 or end - group[0][1] > 64000
        ):
            yield (
                f"{recording}:{group[0][0]}:{group[-1][0]}",
                group[0][1] * 16,
                group[-1][2] * 16,
            )
            group.clear()
        if accepted:
            group.append((sid, start, end))
        if valid:
            previous = max(previous, end)
        seen.add(sid)
    if group:
        yield (
            f"{recording}:{group[0][0]}:{group[-1][0]}",
            group[0][1] * 16,
            group[-1][2] * 16,
        )


def aligned_words(result, language, duration, lid=None):
    """Reject inconsistent times, lexical mismatches and implausible speaking rates."""
    text = result.text
    if not text.strip() or result.language != language:
        raise ValueError("Empty transcript or language mismatch")
    timestamps = []
    previous_start = previous_end = 0.0
    for token in result.time_stamps or []:
        start, end = float(token.start_time), float(token.end_time)
        if not (
            previous_start <= start <= end <= duration
            and previous_end <= end
            and end > 0
        ):
            raise ValueError("Invalid alignment bounds or order")
        timestamps.append(dict(text=token.text, start=start, end=end))
        previous_start, previous_end = start, end
    if not timestamps:
        raise ValueError("Missing alignment")
    words = restore_timestamp_punctuation(text, timestamps)
    if language == "English":
        if " ".join(item["text"] for item in words) != text:
            raise ValueError("Unexpected English word boundaries")
        if not 100 * duration <= 60 * len(words) <= 250 * duration:
            raise ValueError("English speech rate outside 100–250 words/min")
        if lid is not None and lid.predict([text], k=1)[0][0][0] != "__label__en":
            raise ValueError("English language identification failed")
    else:
        han = len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", text))
        units = han + len(re.findall("[A-Za-z0-9]+", text))
        if not han or han < len(re.findall("[A-Za-z]", text)) / 3:
            raise ValueError("Insufficient Chinese text")
        if not 60 * duration <= 60 * units <= 450 * duration:
            raise ValueError("Chinese speech rate outside 60–450 units/min")
    return words


def transcribe(row, root, vad, model, lid):
    import soundfile as sf

    path = root / row["audio_path"]
    recording = row["sample_id"]
    source = row.get("source_language")
    language = row.get("language", {"en": "English", "zh": "Chinese"}.get(source))
    if source is not None and source != LANGUAGES.get(language, (None,))[0]:
        raise ValueError("Source language and direction disagree")
    sliced = "start_sample" in row or "num_samples" in row
    if language not in LANGUAGES:
        raise ValueError("Expected English or Chinese")
    with sf.SoundFile(str(path)) as audio:
        if audio.channels != 1 or audio.samplerate != RATE or not len(audio):
            raise ValueError("Expected a nonempty 16 kHz mono recording")
        if sliced:
            start, size = row.get("start_sample"), row.get("num_samples")
            if (
                "segments" in row
                or type(start) is not int
                or type(size) is not int
                or row.get("sample_rate", RATE) != RATE
                or start < 0
                or size <= 0
                or start + size > len(audio)
            ):
                raise ValueError("Expected one valid sample slice, without segments")
            clips = [(recording, start, start + size)]
        elif "segments" in row:
            if language != "Chinese":
                raise ValueError("WenetSpeech metadata requires Chinese")
            clips = wenet_clips(recording, row["segments"], len(audio))
        else:
            if vad is None or audio.subtype != "PCM_16" or audio.format != "WAV":
                raise ValueError("For VAD, supply --vad and PCM_16 WAV files")
            result, _ = vad.detect(str(path))
            clips = vad_clips(recording, result["timestamps"])
        for key, start, end in clips:
            if not 0 <= start < min(end, len(audio)) or end > len(audio) + 16:
                raise ValueError(f"Invalid audio bounds for {key}")
            n = min(end, len(audio)) - start
            if n < 2 * RATE:
                continue
            audio.seek(start)
            wave = audio.read(n, dtype="float32")
            if len(wave) != n:
                raise ValueError(f"Incomplete audio read for {key}")
            (result,) = model.transcribe(
                audio=[(wave, RATE)], language=language, return_time_stamps=True
            )
            try:
                timestamps = aligned_words(result, language, n / RATE, lid)
            except ValueError as exc:
                print(
                    json.dumps(dict(sample_id=key, rejected=str(exc))), file=sys.stderr
                )
                continue
            yield dict(
                recording_id=row.get("recording_id", recording),
                sample_id=key,
                language=language,
                audio_path=row["audio_path"],
                start_sample=start,
                num_samples=n,
                sample_rate=RATE,
                duration=n / RATE,
                text=result.text,
                timestamps=timestamps,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Recording JSONL")
    parser.add_argument("destination", type=Path, help="Aligned clip JSONL")
    parser.add_argument("--asr", required=True, type=Path)
    parser.add_argument("--aligner", required=True, type=Path)
    parser.add_argument("--vad", type=Path, help="FireRedVAD VAD directory")
    parser.add_argument("--lid", type=Path, help="Optional fastText lid.176.bin")
    parser.add_argument(
        "--attention", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"]
    )
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from qwen_asr import Qwen3ASRModel

    torch.manual_seed(0)
    vad = lid = None
    if args.vad:
        from fireredvad import FireRedVad, FireRedVadConfig

        vad = FireRedVad.from_pretrained(str(args.vad), FireRedVadConfig(use_gpu=False))
    if args.lid:
        import fasttext

        lid = fasttext.load_model(str(args.lid))
    settings = dict(
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation=args.attention,
        local_files_only=True,
    )
    model = Qwen3ASRModel.from_pretrained(
        str(args.asr),
        **settings,
        max_inference_batch_size=1,
        max_new_tokens=512,
        forced_aligner=str(args.aligner),
        forced_aligner_kwargs=settings,
    )
    model.model.eval()
    model.forced_aligner.model.eval()
    config = model.model.thinker.generation_config
    if config.do_sample or config.num_beams != 1:
        raise ValueError("Expected greedy ASR decoding")
    root = args.destination.resolve().parent
    with torch.inference_mode():
        count = convert(
            args.source,
            args.destination,
            lambda row: transcribe(row, root, vad, model, lid),
            many=True,
        )
    print(f"Wrote {count} aligned clips to {args.destination}")


if __name__ == "__main__":
    main()
