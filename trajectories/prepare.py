"""Convert scored Cadence examples to a streaming training manifest."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import unicodedata

import numpy as np

from trajectories import hibiki, infini, ref_trajectory as tr


def convert(source, destination, transform, *, many=False):
    """Stream one record at a time. Keep the previous manifest if any row fails."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError("Input and output must be different files")
    destination.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    written = 0
    with source.open(encoding="utf-8") as stream:
        tmp = NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False
        )
        try:
            with tmp:
                for index, line in enumerate(stream, 1):
                    try:
                        row = json.loads(line)
                        key = row["sample_id"]
                        if not isinstance(key, str) or not key.strip() or key in seen:
                            raise ValueError("Expected a unique non-blank sample_id")
                        seen.add(key)
                        if (
                            not isinstance(row["audio_path"], str)
                            or not row["audio_path"].strip()
                        ):
                            raise ValueError("Expected a non-blank audio_path")
                        audio = Path(row["audio_path"])
                        if not audio.is_absolute():
                            absolute = source.parent / audio
                            try:
                                row["audio_path"] = os.path.relpath(
                                    absolute, destination.parent
                                )
                            except ValueError:  # Distinct Windows drives
                                row["audio_path"] = str(absolute)
                        result = transform(row)
                        if result is None:
                            continue  # A known sample rejection already logged by the caller.
                        for record in result if many else [result]:
                            written += 1
                            print(
                                json.dumps(record, ensure_ascii=False, allow_nan=False),
                                file=tmp,
                            )
                    except Exception as exc:
                        raise ValueError(f"{source.name}:{index}: {exc}") from exc
                if not seen:
                    raise ValueError("Empty input manifest")
            if not written:
                raise ValueError("No valid examples in input manifest")
            Path(tmp.name).replace(destination)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return written


def training_row(row, root, trajectory="adaptive", *, aligner=None, multiplier=None):
    """Prepare one clip. The loader uses trajectory to select the grouping rule."""
    n = row["num_samples"]
    start = row.get("start_sample", 0)
    if type(n) is not int or n <= 0 or type(start) is not int or start < 0:
        raise ValueError("Expected positive num_samples and nonnegative start_sample")
    if (
        row.get("sample_rate", tr.RATE) != tr.RATE
        or abs(n / tr.RATE - row["duration"]) > 0.02
    ):
        raise ValueError("Expected 16 kHz audio and matching clip duration")
    scores = row["prefix_scores"]
    if isinstance(scores, str):
        scores = np.load(root / scores, allow_pickle=False)
        if not isinstance(scores, np.ndarray):
            raise ValueError("Supply a single .npy matrix")
    extra = {"recording_id": row["recording_id"]} if "recording_id" in row else {}
    if trajectory == "hibiki":
        matrix = tr._validate(row, scores)
        writes, eof = hibiki.word_turns(row, n, hibiki.delayed_times(row, matrix))
    elif trajectory == "infini":
        # SimAlign uses the common parallel text, never the teacher score peaks.
        tr._validate(row, scores)
        if aligner is None or multiplier is None:
            raise ValueError("InfiniSST-style requires an aligner and a multiplier")
        writes, eof = infini.labels(row, n, aligner, multiplier)
        extra["infini_multiplier"] = multiplier
    else:
        times, cut = tr.compute(row, scores, trajectory)
        writes, eof = tr.materialize(row, n, times, cut)
    target = unicodedata.normalize("NFC", row["translation"].strip())
    if (not writes and trajectory != "hibiki") or "".join(
        value for _, value in writes
    ) + eof != target:
        raise ValueError(
            "Audio-synchronous writes and final flush must reconstruct the target"
        )
    source, dest = tr.LANGUAGES[row["language"]]
    return dict(
        sample_id=row["sample_id"],
        audio_path=row["audio_path"],
        start_sample=start,
        num_samples=n,
        sample_rate=tr.RATE,
        source_language=source,
        target_language=dest,
        target_text=target,
        writes=writes,
        eof_text=eof,
        trajectory=trajectory,
        **extra,
    )


def prepare(source, destination, trajectory="adaptive", *, labse=None, device="cpu"):
    root = Path(source).resolve().parent
    if trajectory not in tr.TRAJECTORIES:
        raise ValueError("Unknown trajectory")
    if trajectory != "infini":
        if labse is not None:
            raise ValueError("--labse applies only to --trajectory infini")
        return convert(
            source, destination, lambda row: training_row(row, root, trajectory)
        )
    if labse is None:
        raise ValueError("Specify --labse for --trajectory infini")
    with Path(source).open("rb") as stream:
        count = sum(1 for _ in stream)
    plan = iter(infini.schedule(count))
    aligner = infini.Aligner(labse, device)

    def make(row):
        return training_row(
            row, root, "infini", aligner=aligner, multiplier=int(next(plan))
        )

    return convert(source, destination, make)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Scored input JSONL")
    parser.add_argument(
        "destination", type=Path, help="Training JSONL to create or replace"
    )
    parser.add_argument("--trajectory", choices=tr.TRAJECTORIES, default="adaptive")
    parser.add_argument(
        "--labse", type=Path, help="Local pvl/labse_bert directory for infini"
    )
    parser.add_argument(
        "--device", default="cpu", help="SimAlign device, e.g. cpu or cuda:0"
    )
    args = parser.parse_args()
    if (args.trajectory == "infini") != (args.labse is not None):
        parser.error("Supply --labse exactly when using --trajectory infini")
    count = prepare(
        args.source,
        args.destination,
        args.trajectory,
        labse=args.labse,
        device=args.device,
    )
    print(f"Wrote {count} clips to {args.destination}")


if __name__ == "__main__":
    main()
