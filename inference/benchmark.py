"""Paired warm-cache inference timing. Use one process per model size and GPU."""

import argparse
import copy
import json
import math
from collections import Counter
from pathlib import Path

from .translate import BIASES, setup, translate

GROUPS = {"mcif_en2zh": 21, "realsi_long_en2zh": 10, "realsi_long_zh2en": 10, "bstc_dev_zh2en": 16}
LEVELS = {f"L{i}": b for i, b in enumerate(BIASES, 1)}


def inputs(path, use_vad, demo):
    rows = []
    seen = set()
    for line in path.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        sid, source, group = row["sample_id"], row["source_language"], row["subset"]
        if (
            not isinstance(sid, str)
            or not sid
            or source not in ("zh", "en")
            or (group, sid) in seen
        ):
            raise ValueError(f"Bad or duplicate ID or direction: {sid}")
        if group not in GROUPS or not group.endswith(
            "_" + source + "2" + ("zh" if source == "en" else "en")
        ):
            raise ValueError(f"Invalid subset or direction: {group}")
        seen.add((group, sid))
        for field in ("audio_path",) if use_vad else ("audio_path", "flags"):
            p = path.parent / row[field]
            if not p.is_file():
                raise FileNotFoundError(p)
            row[field] = p
        rows.append(row)
    if not rows or (not demo and Counter(x["subset"] for x in rows) != GROUPS):
        raise ValueError(f"Expected {GROUPS}. Use --demo for a small pipeline check.")
    return rows


def order(index):
    return ("off", "write") if index % 2 else ("write", "off")


def aggregate(records):
    if not records or any(
        not (math.isfinite(r[k]) and r[k] > 0)
        for r in records
        for k in ("duration", "processing_s")
    ):
        raise ValueError("Missing or invalid timings")
    rtfs = [r["processing_s"] / r["duration"] for r in records]
    return dict(
        recordings=len(records),
        aggregate_rtf=sum(r["processing_s"] for r in records) / sum(r["duration"] for r in records),
        max_rtf=max(rtfs),
        above_one=sum(x > 1 for x in rtfs),
    )


def summarize(records):
    keys = [
        [(x["subset"], x["sample_id"], x["duration"]) for x in records[m]] for m in ("off", "write")
    ]
    if keys[0] != keys[1] or len(set(keys[0])) != len(keys[0]):
        raise ValueError("Unpaired or duplicate recordings")
    stats = {mode: aggregate(records[mode]) for mode in ("off", "write")}
    stats["overhead_pct"] = 100 * (
        stats["write"]["aggregate_rtf"] / stats["off"]["aggregate_rtf"] - 1
    )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--size", choices=["1.7B", "30B"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--trees", type=Path, required=True)
    parser.add_argument("--onset", type=Path, required=True)
    parser.add_argument("--vad-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accelerated", action="store_true")
    parser.add_argument("--levels", nargs="+", choices=LEVELS, default=list(LEVELS))
    parser.add_argument("--demo", action="store_true", help="Allow reduced coverage or warm-up")
    parser.add_argument("--warmup-chunks", type=int, default=72)
    args = parser.parse_args()
    if (args.size == "30B") != bool(args.base) or (args.size == "1.7B" and args.accelerated):
        parser.error("Supply --base for 30B only. --accelerated requires 30B.")
    if (
        (not args.demo and args.warmup_chunks != 72)
        or args.warmup_chunks < 1
        or len(set(args.levels)) != len(args.levels)
    ):
        parser.error("Use unique levels and 72 warm-up chunks for paper runs")
    rows = inputs(args.manifest, bool(args.vad_dir), args.demo)
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    import soundfile as sf
    from .lexicon import Prefer

    args.source = rows[0]["source_language"]
    args.reencode = "write"
    args.bias = LEVELS[args.levels[0]]
    args.no_early_release = False
    seed = setup(args)
    guards = {
        lang: Prefer(
            "zh" if lang == "en" else "en",
            "bounded",
            torch.device("cuda:0"),
            seed.model.processor.tokenizer,
        )
        for lang in ("en", "zh")
    }
    seed.close()

    def run(row, mode, warm=False):
        args.source = row["source_language"]
        args.audio = row["audio_path"]
        args.sample_id = row["sample_id"]
        args.flags = None if args.vad_dir else row["flags"]
        args.reencode = mode
        cfg = copy.deepcopy(seed.cfg)
        cfg["task"].update(
            source_language=args.source, target_language="zh" if args.source == "en" else "en"
        )
        session = type(seed)(
            seed.model,
            cfg,
            source=args.source,
            bias=args.bias,
            mode=mode,
            onset=seed.onset,
            lexical_guard=guards[args.source],
            trees=seed.trees,
            early_release=True,
        )
        try:
            result = translate(args, session=session, limit=args.warmup_chunks if warm else None)
            return dict(result, subset=row["subset"])
        finally:
            session.close()

    report = dict(
        size=args.size,
        gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        accelerated=args.accelerated,
        demo=args.demo,
        warmup_chunks=args.warmup_chunks,
        levels={},
    )
    for level in args.levels:
        args.bias = LEVELS[level]
        for lang, mode in (("zh", "write"), ("en", "off")):
            exemplar = next(
                (
                    x
                    for x in rows
                    if x["source_language"] == lang
                    and sf.info(x["audio_path"]).frames >= args.warmup_chunks * 6400
                ),
                None,
            )
            if exemplar is None and not args.demo:
                raise ValueError(f"Missing warm-up example for {lang}")
            run(exemplar or rows[0], mode, True)
        results = {"off": [], "write": []}
        for i, row in enumerate(rows):
            for mode in order(i):
                item = run(row, mode)
                folder = args.output / level / mode
                folder.mkdir(exist_ok=True, parents=True)
                with (folder / (row["subset"] + ".jsonl")).open("a", encoding="utf8") as fp:
                    fp.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
                results[mode].append(
                    {k: item[k] for k in ("subset", "sample_id", "duration", "processing_s")}
                )
        stats = summarize(results)
        report["levels"][level] = dict(bias=args.bias, **stats)
        print(level, stats, flush=True)
    (args.output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
