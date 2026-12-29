"""Validate the figure data, tables and gap ordering against independent summaries."""

from collections import defaultdict

import numpy as np
from bootstrap import (
    METRICS,
    PANELS,
    intervals,
    main_comparisons,
    read,
    reencoding_comparisons,
    trajectory_comparisons,
)
from check_events import check as verify_events
from check_timing import calibration, close, replay


def group(data, keys):
    d = defaultdict(list)
    for r in data:
        d[tuple(r[x] for x in keys)].append(r)
    return d


def mean(rows, keys):
    assert {r["subset"] for r in rows} == set(PANELS) and len(rows) == len(PANELS)
    return np.array([[r[k] for k in keys] for r in rows], float).mean(axis=0)


def figures():
    f = read("figures-3-and-6.csv")
    u = group(f, ["system", "setting"])
    assert len(f) == 108 and len(u) == 27
    observed = {(r["system"], r["setting"], r["subset"]): r for r in f}
    means = read("main-means.csv")
    for r in means:
        close(mean(u[r["system"], r["setting"]], METRICS), [r[k] for k in METRICS])
        observed[r["system"], r["setting"], "macro"] = r
    assert len(observed) == 135
    for r in read("main-margins.csv"):
        t, m = r["subset"], r["metric"]
        a = float(observed["Cadence 30B", "L2", t][m])
        b = float(observed[r["baseline"], r["setting"], t][m])
        scores = [
            float(x[m])
            for (sys, setting, ds), x in observed.items()
            if t == ds and not sys.startswith("Cadence ")
        ]
        assert len(scores) == 17
        optimum = min(scores) if m in ["PWR_pct", "MetricX"] else max(scores)
        close(
            [a, b, b, a - b],
            [r["Cadence_30B_L2"], r["baseline_value"], optimum, r["difference"]],
        )
        if m != "BLEU":
            assert (a < b) if m in ["MetricX", "PWR_pct"] else (a > b)
    for size in ("1.7B", "30B"):
        for t in PANELS:
            k = "Cadence " + size
            wait = float(observed[k, "L2", t]["PWR_pct"])
            assert all(
                wait < float(r["PWR_pct"])
                for (sys, _, ds), r in observed.items()
                if t == ds and not sys.startswith("Cadence ")
            )
    quality = METRICS[-4:]
    names = ["training", "reencoding_at_WRITE", "setting"]
    detail = group(read("figure-4-settings.csv"), names)
    values = {}
    for r in read("figure-4.csv"):
        key = tuple(r[c] for c in names)
        values[key] = mean(detail[key], quality)
        close(values[key], [r[c] for c in quality])
        if key[:2] == ("Dual", "on"):
            close(
                values[key],
                [observed["Cadence 1.7B", key[2], "macro"][m] for m in quality],
            )
    assert len(values) == 20
    for (tr, flag, level), point in values.items():
        if flag == "on":
            assert np.all((point - values[tr, "off", level]) * [1, -1, 1, 1] > 0)
    print("Figures 3, 4 and 6 and main margins checked.")


def timing():
    times = group(read("timing-recordings.csv"), ["model", "level", "reencoding"])
    total = {}
    assert len(times) == 20
    for r in read("figure-5.csv"):
        k = r["model"], r["level"], r["reencoding"]
        block = times[k]
        assert len(block) == int(r["recordings"]) == 57
        audio, compute, rtf = np.array(
            [[v[m] for v in block] for m in ("audio_s", "processing_s", "RTF")], float
        )
        close(compute / audio, rtf)
        total[k] = compute.sum() / audio.sum()
        close(
            [audio.sum(), compute.sum(), total[k], rtf.max(), (rtf >= 1).sum()],
            [
                r[m]
                for m in (
                    "audio_s",
                    "processing_s",
                    "Aggregate_RTF",
                    "Maximum_RTF",
                    "recordings_ge_1",
                )
            ],
        )
        assert rtf.max() < 1
    for r in read("timing-overhead.csv"):
        off, on = [total[r["model"], r["level"], v] for v in ["off", "on"]]
        close([off, on, (on / off - 1) * 100], [r["off"], r["on"], r["overhead_pct"]])
    print("Figure 5 checked using all 1,140 timings.")


def spacing():
    trains = read("trajectory-intervals.csv")
    tests = group(read("test-interval-recordings.csv"), ["method"])
    ranks = []
    names = []
    for tr in sorted(trains, key=lambda r: float(r["train_gaps_gt_2p4s_pct"])):
        label = tr["method"]
        names.append("Cadence" if label == "Adaptive Scheduling" else label)
        rows = tests[label,]
        assert len(rows) == 57
        for k in ["gaps", "gaps_gt_2p4s", "visible_updates"]:
            assert sum(int(r[k]) for r in rows) == int(tr["test_" + k])
        for k in ["train_", "test_"]:
            close(
                100 * int(tr[k + "gaps_gt_2p4s"]) / int(tr[k + "gaps"]),
                tr[k + "gaps_gt_2p4s_pct"],
            )
        ranks.append(
            [
                float(tr[x])
                for x in [
                    "train_gaps_gt_2p4s_after_delays_pct",
                    "test_gaps_gt_2p4s_pct",
                    "test_macro_PWR_pct",
                ]
            ]
        )
    assert len(names) == 5 and (np.diff(ranks, axis=0) > 0).all()
    print(
        "Order by long training gaps, pooled long test gaps and test PWR by setting (early release on)"
    )
    print(" < ".join(names))
    for subset in [*PANELS, "macro"]:
        rows = [
            r
            for r in read("tables-2-and-3.csv")
            if r["subset"] == subset and r["early_release"] == "on"
        ]
        assert [r["method"] for r in sorted(rows, key=lambda r: float(r["PWR_pct"]))] == names
        print(
            subset,
            [
                round(float(r["PWR_pct"]), 3)
                for r in sorted(rows, key=lambda r: float(r["PWR_pct"]))
            ],
        )


def verify_intervals():
    main_comparisons()
    trajectory_comparisons()
    reencoding_comparisons()
    recorded = read("paired-intervals.csv")
    assert len(recorded) == len(intervals)
    for r, v in zip(recorded, intervals):
        for f in ("experiment", "subset", "contrast", "metric", "unit"):
            assert r[f] == v[f]
        for f in ("estimate", "lower_95", "upper_95", "draws"):
            close(r[f], v[f])
    print(len(recorded), "paired intervals verified.")


if __name__ == "__main__":
    import argparse

    import bootstrap

    if not __debug__:
        raise RuntimeError("Verification requires assertions. Remove -O and unset PYTHONOPTIMIZE.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=bootstrap.Path, default=bootstrap.ARCHIVE)
    bootstrap.ARCHIVE = parser.parse_args().archive
    figures()
    timing()
    verify_events()
    spacing()
    verify_intervals()
    replay()
    calibration()
    print("All checks passed.")
