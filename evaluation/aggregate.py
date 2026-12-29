"""Validate four-setting coverage and compute equal-setting macro scores."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from score import digest, number, read, segment_scores

PANELS = {
    "mcif_en2zh": (21, 919),
    "realsi_long_en2zh": (10, 346),
    "realsi_long_zh2en": (10, 431),
    "bstc_dev_zh2en": (16, 956),
}
METRICS = (
    "LongYAAL_s",
    "TTFT_s",
    "GapP95_s",
    "PWR_pct",
    "BLEU",
    "COMET",
    "MetricX",
    "BLEURT",
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def panel(root, name, paper):
    path = root / name
    summary = load(path / "scores.json")
    aligned = path / "aligned.jsonl"
    if sha256(aligned.read_bytes()).hexdigest() != summary["aligned_sha256"]:
        raise ValueError(f"Changed aligned file in {path}")
    rows = read(aligned)
    ids = {d["sample_id"] for d in summary["details"]}
    n = len(ids)
    if (
        not n
        or len(summary["details"]) != n
        or summary["recordings"] != n
        or ids != {r["id"] for r in rows}
        or len(rows) != summary["segments"]
        or summary["target"] != name[-2:]
        or summary["GapP95_s_n"] != n
        or summary["PWR_pct_n"] != n
        or paper
        and (n, len(rows)) != PANELS[name]
    ):
        raise ValueError(f"Incomplete or inconsistent coverage in {path}")
    expected = digest(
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
    if expected != summary["references_sha256"]:
        raise ValueError(f"Changed references in {path}")
    for key, value in segment_scores(rows, name[-2:]).items():
        if summary[key] != value:
            raise ValueError(f"Inconsistent {key} in {path}")
    for key in ("GapP95_s", "PWR_pct"):
        if summary[key] != fmean(number(d[key]) for d in summary["details"]):
            raise ValueError(f"Inconsistent {key} in {path}")
    for metric in ("COMET", "MetricX", "BLEURT"):
        data = load(path / f"{metric}.json")
        if (
            data["segments"] != len(rows)
            or data["aligned_sha256"] != summary["aligned_sha256"]
        ):
            raise ValueError(f"Stale {metric} scores in {path}")
        summary[metric] = data[metric]
    settings = {
        k: v
        for k, v in summary["settings"].items()
        if k not in {"source_language", "target_language"}
    }
    result = {k: number(summary[k]) for k in METRICS}
    result.update(
        recordings=n,
        segments=len(rows),
        TTFT_n=summary["TTFT_n"],
        LongYAAL_n=summary["LongYAAL_n"],
    )
    return result, (expected, summary["vad_sha256"]), settings


def aggregate(roots, paper):
    data = {}
    bindings = {}
    for root in roots:
        if root.name in data:
            raise ValueError("Each run directory needs a unique name")
        panels = {}
        config = None
        for name in PANELS:
            row, binding, settings = panel(root, name, paper)
            if bindings.setdefault(name, binding) != binding:
                raise ValueError(f"Reference or VAD mismatch across runs for {name}")
            if config is not None and settings != config:
                raise ValueError(f"Mixed model or decoding settings in {root}")
            config = settings
            panels[name] = row
        macro = {key: fmean(row[key] for row in panels.values()) for key in METRICS}
        data[root.name] = {"settings": config, "panels": panels, "macro": macro}
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument(
        "--paper",
        action="store_true",
        help="Enforce original recording and segment counts",
    )
    args = parser.parse_args()
    print(json.dumps(aggregate(args.runs, args.paper), indent=2, allow_nan=False))
