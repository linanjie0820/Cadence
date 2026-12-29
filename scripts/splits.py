"""Bind the public slice index to locally licensed FLORAS / WenetSpeech files."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_index(path):
    seen = set()
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = row["sample_id"]
            if not key or key in seen or row["source_language"] not in {"en", "zh"}:
                raise ValueError(f"Invalid or duplicate sample: {key}")
            seen.add(key)
            row["start_sample"] = int(row["start_sample"])
            row["num_samples"] = int(row["num_samples"])
            if row["start_sample"] < 0 or row["num_samples"] <= 0:
                raise ValueError(f"Bad slice: {key}")
            yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, default=ROOT / "splits/train.tsv")
    p.add_argument("--subset", choices=["all", "parent", "fit"], default="all")
    p.add_argument("--recordings", type=Path, help="JSONL of recording_id and audio_path")
    p.add_argument("--output", type=Path)
    p.add_argument("--check-audio", action="store_true")
    p.add_argument("--select", type=Path, help="Subset an existing JSONL manifest by sample_id")
    a = p.parse_args()
    if (a.select and a.recordings) or bool(a.output) != bool(a.select or a.recordings):
        p.error("Supply either --recordings or --select with --output, or omit both for counts")
    rows = [
        r
        for r in read_index(a.index)
        if a.subset == "all"
        or (a.subset == "fit" and r.get("controller") == "fit")
        or (a.subset == "parent" and r.get("controller") in ("fit", "other"))
    ]
    if not rows:
        raise ValueError("Empty selection")
    print(len(rows), dict(Counter(r["source_language"] for r in rows)))
    if not a.output:
        return
    lookup = {}
    manifest = a.select or a.recordings
    key = "sample_id" if a.select else "recording_id"
    needed = {r[key] for r in rows}
    with manifest.open(encoding="utf8") as f:
        for line in f:
            obj = json.loads(line)
            k = obj[key]
            if k not in needed:
                continue
            if k in lookup:
                raise ValueError(f"Duplicate {key}: {k}")
            path = (manifest.resolve().parent / obj["audio_path"]).resolve(strict=True)
            obj["audio_path"] = str(path)
            lookup[k] = obj
    missing = needed - lookup.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} files or samples, e.g. {min(missing)}")
    lengths = {}

    def bind(r):
        item = lookup[r[key]]
        if a.select:
            for field in ["source_language", "start_sample", "num_samples"]:
                if r[field] != item[field]:
                    raise ValueError(f"Mismatch in {field} for {item[key]}")
            return item
        return {
            **{k: v for k, v in r.items() if k != "controller"},
            "audio_path": item["audio_path"],
        }

    for row in rows:
        item = bind(row)
        if a.check_audio:
            import soundfile as sf

            path = item["audio_path"]
            if path not in lengths:
                info = sf.info(path)
                if info.samplerate != 16000 or info.channels != 1:
                    raise ValueError(f"Expected 16 kHz mono: {path}")
                lengths[path] = info.frames
            if row["start_sample"] + row["num_samples"] > lengths[path]:
                raise ValueError(f"Slice past EOF: {row['sample_id']}")
    a.output.parent.mkdir(exist_ok=True, parents=True)
    with a.output.open("x", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(bind(row), ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
