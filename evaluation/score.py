"""Evaluate one dataset, direction and system setting at a time."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import fmean

import numpy as np


def read(path):
    data = Path(path).read_text(encoding="utf-8-sig")
    try:
        single = json.loads(data)
        rows = single if isinstance(single, list) else [single]
    except json.JSONDecodeError:
        rows = [json.loads(x) for x in data.splitlines() if x.strip()]
    if not rows:
        raise ValueError(f"Empty input: {path}")
    return rows


def index(rows, expected=None):
    if not rows or any(
        not isinstance(r.get("sample_id"), str) or not r["sample_id"].strip()
        for r in rows
    ):
        raise ValueError("Expected nonempty string sample IDs")
    result = {r["sample_id"]: r for r in rows}
    if len(result) != len(rows) or (
        expected is not None and result.keys() != expected.keys()
    ):
        raise ValueError("Duplicate or mismatched sample IDs")
    return result


def number(x):
    if type(x) not in (float, int) or not isfinite(x):
        raise ValueError(f"Expected a finite number, received {x!r}")
    return x


def samples(record):
    return round(number(record["duration"]) * 16000)


def timing(record, mask=None):
    n = samples(record)
    if (
        not isinstance(record["events"], list)
        or not isinstance(record["prediction"], str)
        or any(not isinstance(e.get("text"), str) for e in record["events"])
    ):
        raise ValueError("Expected a prediction and an array of text events")
    if n <= 0 or "".join(e["text"] for e in record["events"]) != record["prediction"]:
        raise ValueError(
            "Expected positive duration and append-only events matching prediction"
        )
    times = []
    prev = 0
    for e in record["events"]:
        t = number(e["t"])
        if not prev <= t <= record["duration"] * 1000 + 1e-6:
            raise ValueError("Event out of order or outside recording")
        prev = t
        sample = round(t * 16)
        if (not times or sample != times[-1]) and any(c.isalnum() for c in e["text"]):
            times.append(sample)
    result = {
        "sample_id": record["sample_id"],
        "updates": len(times),
        "GapP95_s": float(np.percentile(np.diff(times), 95) / 16000)
        if len(times) > 1
        else None,
    }
    if "processing_s" in record:
        seconds = number(record["processing_s"])
        if not isfinite(seconds) or seconds < 0:
            raise ValueError("Expected nonnegative processing_s")
        result["RTF"] = seconds / record["duration"]
    if mask is not None:
        flags = np.asarray(mask)
        if (
            flags.shape != (max(0, (n - 400) // 160 + 1),)
            or not np.isin(flags, [0, 1]).all()
        ):
            raise ValueError(
                "Expected one binary flag per complete 25 ms frame at a 10 ms hop"
            )
        # A centre exactly on an update belongs to the interval ending there.
        active = 200 + 160 * np.flatnonzero(flags)
        gaps = np.bincount(
            np.searchsorted(times, active, side="left"), minlength=len(times) + 1
        )
        result["active_s"] = len(active) / 100
        result["PWR_pct"] = (
            100 * int(np.maximum(gaps - 240, 0).sum()) / len(active)
            if len(active)
            else None
        )
    return result


def units(record, target):
    # Stamp each unit when its last character arrives, even across partial writes.
    times = [round(e["t"] * 16) / 16 for e in record["events"] for _ in e["text"]]
    pattern = r"\S" if target == "zh" else r"\S+"
    return [
        (m.group(), times[m.end() - 1])
        for m in re.finditer(pattern, record["prediction"])
    ]


def normalized(text, target):
    if not isinstance(text, str):
        raise TypeError("Expected text")
    return ("" if target == "zh" else " ").join(text.split())


def segment(row, end, target, tokens):
    """Build one segment from original units. Never trust stored latency values."""
    from omnisteval import Instance, YAALScorer

    sid = row["id"]
    offset = number(row["offset_ms"])
    duration = number(row["source_length"])
    ref = normalized(row["reference"], target)
    if not (
        ref
        and isinstance(row["source"], str)
        and row["source"].strip()
        and 0 <= offset < end
        and 0 < duration <= end - offset + 1e-6
    ):
        raise ValueError(f"Invalid reference or time range for {sid}")
    times = [ms for _, ms in tokens]
    pred = ("" if target == "zh" else " ").join(w for w, _ in tokens)
    delays = [ms - offset for ms in times]
    instance = Instance(
        prediction=pred,
        reference=ref,
        latency_unit="char" if target == "zh" else "word",
        emission_cu=delays,
        source_length=duration,
        time_to_recording_end=end - offset,
    )
    return {
        "id": sid,
        "source": row["source"],
        "reference": ref,
        "offset_ms": offset,
        "source_length": duration,
        "prediction": pred,
        "emission_abs_ms": times,
        "ttft_ms": delays[0] if delays else None,
        "longyaal_ms": YAALScorer(is_longform=True).compute(instance)
        if delays
        else None,
    }


def check_segments(sid, rows, end, target):
    if not rows:
        raise ValueError(f"No reference segments for {sid}")
    previous = -1
    for row in rows:
        if number(row["offset_ms"]) <= previous:
            raise ValueError(f"Duplicate or unsorted sentence onsets for {sid}")
        previous = row["offset_ms"]
        segment(row, end, target, [])


def boundaries(sid, rows, tokens, target):
    """Use OmniSTEval's in-memory SoftSegmenter operations one recording at a time."""
    from omnisteval import Word, align_sequences, tokenize_words
    from omnisteval.alignment import process_alignment

    chars = target == "zh"
    ref = []
    for i, row in enumerate(rows):
        text = normalized(row["reference"], target)
        ref.extend(
            Word(t, seq_id=i, emission_cu=row["offset_ms"])
            for t in (list(text) if chars else text.split())
        )
    hyp = [Word(t, emission_cu=ms) for t, ms in tokens]
    ref, hyp = tokenize_words([ref, hyp], None)
    a, b = align_sequences(ref, hyp, chars)
    aligned = process_alignment(a, b, chars)
    assigned = [(w.original, w.emission_cu) for w in aligned]
    missing = len(tokens) - len(assigned)
    # 0.1.10 can drop leading punctuation when the first reference is
    # non-punctuation. Restore only a verified punctuation-only prefix.
    if (
        missing > 0
        and assigned == tokens[missing:]
        and all(
            unicodedata.category(c).startswith("P")
            for text, _ in tokens[:missing]
            for c in text
        )
    ):
        first = aligned[0].seq_id if aligned else 0
        rows[first]["restored_prefix_units"] = missing
        counts = [0] * len(rows)
        counts[first] = missing
    elif assigned != tokens:
        raise ValueError(
            f"OmniSTEval changed units or times for {sid}. Supply reviewed segment predictions with --aligned."
        )
    else:
        counts = [0] * len(rows)
    last = 0
    for w in aligned:
        if not last <= w.seq_id < len(rows):
            raise ValueError(f"Nonmonotonic alignment for {sid}")
        last = w.seq_id
        counts[last] += 1
    return counts


def align(records, refs, target):
    result = []
    for sid, rec in records.items():
        end = samples(rec) / 16
        tokens = units(rec, target)
        entry = refs[sid]
        if entry.get("num_samples", samples(rec)) != samples(rec):
            raise ValueError(f"Reference duration differs for {sid}")
        rows = [
            {
                "id": sid,
                "offset_ms": s["offset_ms"],
                "source_length": s["duration_ms"],
                "source": s["source"],
                "reference": s["reference"],
            }
            for s in entry["segments"]
        ]
        check_segments(sid, rows, end, target)
        sizes = boundaries(sid, rows, tokens, target)
        start = 0
        for row, size in zip(rows, sizes, strict=True):
            item = segment(row, end, target, tokens[start : start + size])
            if "restored_prefix_units" in row:
                item["restored_prefix_units"] = row["restored_prefix_units"]
            result.append(item)
            start += size
    return result


def reviewed(records, rows, target):
    """Accept reviewed boundaries and derive emissions from the original streams."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["id"]].append(row)
    if grouped.keys() != records.keys():
        raise ValueError("Aligned recording IDs differ from predictions")
    checked = []
    for sid, rec in records.items():
        end = samples(rec) / 16
        tokens = units(rec, target)
        check_segments(sid, grouped[sid], end, target)
        start = 0
        for row in grouped[sid]:
            text = normalized(row["prediction"], target)
            stop = start + (len(text) if target == "zh" else len(text.split()))
            item = segment(row, end, target, tokens[start:stop])
            if item["prediction"] != text:
                raise ValueError(f"Aligned text differs from prediction for {sid}")
            for field in ("emission_abs_ms", "longyaal_ms", "ttft_ms"):
                if field in row and row[field] != item[field]:
                    raise ValueError(f"Stale {field} for {sid}")
            checked.append(item)
            start = stop
        if start != len(tokens):
            raise ValueError(f"Missing aligned units for {sid}")
    return checked


def validate_segments(records, rows):
    by_id = defaultdict(list)
    for row in rows:
        by_id[row["id"]].append(row["prediction"])
    if by_id.keys() != records.keys():
        raise ValueError("Aligned recording IDs differ from predictions")
    for sid, rec in records.items():
        if "".join("".join(by_id[sid]).split()) != "".join(rec["prediction"].split()):
            raise ValueError(f"Aligned text differs from prediction for {sid}")


def segment_scores(rows, target):
    from sacrebleu.metrics import BLEU

    bleu = BLEU(tokenize="zh" if target == "zh" else "13a")
    score = bleu.corpus_score(
        [r["prediction"] for r in rows], [[r["reference"] for r in rows]]
    )
    result = {
        "segments": len(rows),
        "BLEU": score.score,
        "signature": str(bleu.get_signature()),
    }
    for key, name in [("longyaal_ms", "LongYAAL"), ("ttft_ms", "TTFT")]:
        values = [r[key] for r in rows if r[key] is not None]
        result[name + "_n"] = len(values)
        result[name + "_s"] = fmean(values) / 1000 if values else None
    return result


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--vad", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--references", type=Path)
    source.add_argument("--aligned", type=Path)
    parser.add_argument("--target", choices=["zh", "en"])
    parser.add_argument("--save-aligned", type=Path)
    parser.add_argument("--output", type=Path, help="New JSON file instead of stdout")
    args = parser.parse_args()
    if (args.references or args.aligned) and not args.target:
        parser.error("Specify --target for segment scoring")
    if args.save_aligned and not (args.references or args.aligned):
        parser.error("--save-aligned requires --references or --aligned")
    records = index([r for p in args.predictions for r in read(p)])
    masks = index(read(args.vad), records) if args.vad else None
    settings = {}
    for field in (
        "model_size",
        "initial_WRITE_bias",
        "reencoding",
        "early_release",
        "onset_head",
        "score_previews",
        "accelerated",
        "target_language",
        "source_language",
    ):
        values = {r.get(field) for r in records.values()}
        if len(values) > 1:
            raise ValueError(f"Mixed {field} in one run")
        if field in next(iter(records.values())):
            settings[field] = values.pop()
    if args.target and settings.get("target_language", args.target) != args.target:
        raise ValueError("Target differs from prediction language")
    if masks:
        for sid, m in masks.items():
            if m.get("num_samples", samples(records[sid])) != samples(records[sid]):
                raise ValueError(f"VAD duration differs for {sid}")
    details = [
        timing(r, masks[k]["flags"] if masks else None) for k, r in records.items()
    ]
    result = {"recordings": len(records), "details": details}
    result["settings"] = settings
    if masks:
        result["vad_sha256"] = digest(masks)
    for key in ["GapP95_s", "PWR_pct"]:
        if key in details[0]:
            vals = [d[key] for d in details if d[key] is not None]
            result[key] = fmean(vals) if vals else None
            result[key + "_n"] = len(vals)
    if all("RTF" in d for d in details):
        result["Aggregate_RTF"] = sum(
            r["processing_s"] for r in records.values()
        ) / sum(r["duration"] for r in records.values())
        result["Maximum_RTF"] = max(d["RTF"] for d in details)
        result["recordings_ge_1"] = sum(d["RTF"] >= 1 for d in details)
    if args.references or args.aligned:
        rows = (
            reviewed(records, read(args.aligned), args.target)
            if args.aligned
            else align(records, index(read(args.references), records), args.target)
        )
        validate_segments(records, rows)
        result.update(segment_scores(rows, args.target))
        result["target"] = args.target
        result["restored_prefix_units"] = sum(
            r.get("restored_prefix_units", 0) for r in rows
        )
        result["references_sha256"] = digest(
            sorted(
                (
                    r["id"],
                    float(r["offset_ms"]),
                    float(r["source_length"]),
                    r["source"],
                    r["reference"],
                )
                for r in rows
            )
        )
        if args.save_aligned:
            with args.save_aligned.open("x", encoding="utf8") as f:
                for r in rows:
                    print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=f)
            result["aligned_sha256"] = hashlib.sha256(
                args.save_aligned.read_bytes()
            ).hexdigest()
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf8") as f:
            print(output, file=f)
    else:
        print(output)


if __name__ == "__main__":
    main()
