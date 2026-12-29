"""Run one optional neural metric on aligned segments in its own environment."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean


def triples(rows):
    return [
        {
            "source": r["source"],
            "hypothesis": r["prediction"],
            "reference": r["reference"],
        }
        for r in rows
    ]


def metricx_scores(inputs, outputs):
    for a, b in zip(inputs, outputs, strict=True):
        if any(a[k] != b[k] for k in a):
            raise ValueError("MetricX output text or order differs from alignment")
        yield float(b["prediction"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aligned", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--comet", type=Path, metavar="CHECKPOINT")
    group.add_argument("--bleurt", type=Path, metavar="MODEL_DIR")
    group.add_argument("--export-metricx", type=Path)
    group.add_argument("--metricx-output", type=Path)
    parser.add_argument("--gpus", type=int, choices=[0, 1], default=0)
    parser.add_argument(
        "--output", type=Path, help="New metric JSON file instead of stdout"
    )
    args = parser.parse_args()
    if args.output and args.export_metricx:
        parser.error("--output applies to metric scores only")
    rows = [
        json.loads(line)
        for line in args.aligned.read_text(encoding="utf-8-sig").splitlines()
    ]
    if not rows:
        parser.error("Empty aligned file")
    if args.export_metricx:
        with args.export_metricx.open("x", encoding="utf8") as out:
            for row in triples(rows):
                print(json.dumps(row, ensure_ascii=False), file=out)
        return
    if args.metricx_output:
        name = "MetricX"
        with args.metricx_output.open(encoding="utf8") as f:
            values = list(metricx_scores(triples(rows), map(json.loads, f)))
    elif args.comet:
        from comet import load_from_checkpoint

        name = "COMET"
        model = load_from_checkpoint(str(args.comet))
        inputs = [
            {"src": r["source"], "mt": r["prediction"], "ref": r["reference"]}
            for r in rows
        ]
        values = [
            100 * float(s)
            for s in model.predict(inputs, batch_size=16, gpus=args.gpus).scores
        ]
    else:
        from bleurt import score

        name = "BLEURT"
        model = score.BleurtScorer(str(args.bleurt))
        values = model.score(
            references=[r["reference"] for r in rows],
            candidates=[r["prediction"] for r in rows],
        )
    if len(values) != len(rows):
        raise ValueError("Missing segment scores")
    report = json.dumps(
        {
            "segments": len(rows),
            name: fmean(values),
            "aligned_sha256": hashlib.sha256(args.aligned.read_bytes()).hexdigest(),
        },
        allow_nan=False,
    )
    if args.output:
        with args.output.open("x", encoding="utf8") as f:
            print(report, file=f)
    else:
        print(report)


if __name__ == "__main__":
    main()
