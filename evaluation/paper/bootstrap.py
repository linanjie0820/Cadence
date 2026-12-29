"""Recompute pointwise 95% percentile intervals for measured contrasts, with Python 3 and NumPy.

Place Cadence-results.zip beside this script. Record indices are local to
each experiment. Only observations within the same experiment are paired.
"""

import csv
import io
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ARCHIVE = Path(__file__).with_name("Cadence-results.zip")
PANELS = {
    "mcif_en2zh": 21,
    "realsi_long_en2zh": 10,
    "realsi_long_zh2en": 10,
    "bstc_dev_zh2en": 16,
}
DRAWS = 10000
SEED = 20261226
METRICS = [
    "LongYAAL_s",
    "TTFT_s",
    "GapP95_s",
    "PWR_pct",
    "COMET",
    "MetricX",
    "BLEURT",
    "BLEU",
]


def open_numeric(filename):
    """Read from the anonymous data archive."""
    if Path(filename).name != filename:
        raise ValueError("An archive member must be a local filename.")
    with zipfile.ZipFile(ARCHIVE) as archive:
        return io.BytesIO(archive.read(filename))


def read(filename):
    with io.TextIOWrapper(open_numeric(filename), encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def paired_scores(filename, keys, columns, score):
    rng = np.random.default_rng(SEED)
    w = {
        s: np.vstack([np.ones(n), rng.multinomial(n, [1 / n] * n, size=DRAWS)])
        for s, n in PANELS.items()
    }
    rows = defaultdict(dict)
    for r in read(filename):
        k = tuple(r[c] for c in keys)
        t, i = r["subset"], int(r["record"])
        assert i not in rows[k, t]
        rows[k, t][i] = r
    result = {}
    counts = {}
    for (k, t), by_record in rows.items():
        assert set(by_record) == set(range(PANELS[t]))
        for i, r in by_record.items():
            assert counts.setdefault((t, i), r["segments"]) == r["segments"]
        z = np.array([[float(by_record[i][col]) for col in columns] for i in range(PANELS[t])])
        result[k, t] = score((w[t] @ z).T, PANELS[t])
        assert np.isfinite(result[k, t]).all()
    for k in sorted({k for k, t in rows}):
        result[k, "macro"] = np.mean([result[k, t] for t in PANELS], axis=0)
    return result


def tab_metrics(x, n):
    bp = np.minimum(0, 1 - x[11] / x[10])
    bleu = 100 * np.exp(bp + np.mean(np.log(x[12:16] / x[16:20]), axis=0))
    return np.stack(
        [
            x[0] / x[1],
            x[2] / x[3],
            x[4] / n,
            x[5] / n,
            100 * x[7] / x[6],
            x[8] / x[6],
            x[9] / x[6],
            bleu,
        ]
    )


intervals = []


def contrast(experiment, subset, name, metric, delta, point=None):
    assert delta.shape == (DRAWS + 1,) and np.isfinite(delta).all()
    if point is not None:
        assert abs(delta[0] - float(point)) < 1e-6
    lo, hi = np.quantile(delta[1:], [0.025, 0.975])
    units = (
        "s"
        if metric.endswith("_s")
        else "percentage points"
        if metric == "PWR_pct"
        else "%"
        if metric == "relative_PWR_reduction_pct"
        else "score"
    )
    intervals.append(
        {
            "experiment": experiment,
            "subset": subset,
            "contrast": name,
            "metric": metric,
            "unit": units,
            "estimate": delta[0],
            "lower_95": lo,
            "upper_95": hi,
            "draws": DRAWS,
        }
    )


def main_comparisons():
    x = paired_scores(
        "main-contrast-recordings.csv",
        ("system", "setting"),
        ["segments", "comet_sum", "lag_sum_s", "lag_n", "PWR_pct"],
        lambda z, n: np.stack([100 * z[1] / z[0], z[2] / z[3], z[4] / n]),
    )
    for r in read("main-margins.csv"):
        t, m = r["subset"], r["metric"]
        if m not in ("COMET", "PWR_pct"):
            continue
        a = x[("Cadence 30B", "L2"), t]
        b = x[(r["baseline"], r["setting"]), t]
        name = "Cadence 30B L2 minus " + r["baseline"] + " " + r["setting"]
        i = 0 if m == "COMET" else 2
        contrast("Main", t, name, m, a[i] - b[i], r["difference"])
        if t == "macro" and m == "COMET":
            contrast("Main", t, name, "LongYAAL_s", a[1] - b[1])
        if t == "macro" and m == "PWR_pct":
            contrast(
                "Main",
                t,
                "Cadence 30B L2 relative to " + r["baseline"] + " " + r["setting"],
                "relative_PWR_reduction_pct",
                100 * (1 - a[2] / b[2]),
            )


def trajectory_comparisons():
    cols = [
        "lag_sum_s",
        "lag_n",
        "ttft_sum_s",
        "ttft_n",
        "GapP95_s",
        "PWR_pct",
        "segments",
        "comet_sum",
        "metricx_sum",
        "bleurt_sum",
        "hyp_len",
        "ref_len",
        "hits1",
        "hits2",
        "hits3",
        "hits4",
        "total1",
        "total2",
        "total3",
        "total4",
    ]
    x = paired_scores("trajectory-recordings.csv", ("method", "early_release"), cols, tab_metrics)
    adaptive = "Adaptive Scheduling"
    schedules = ["Direct Release", "Fixed Spacing", adaptive]
    for r in read("tables-2-and-3.csv"):
        k = adaptive if r["method"] == "Cadence" else r["method"]
        z = x[(k, r["early_release"]), r["subset"]]
        np.testing.assert_allclose(z[:, 0], [float(r[m]) for m in METRICS], rtol=0, atol=1e-6)

    def add(tab, tag, a, b):
        for i, m in enumerate(METRICS):
            contrast(tab, "macro", tag, m, x[a, "macro"][i] - x[b, "macro"][i])

    for b in ("InfiniSST-style", "Hibiki-style"):
        add("Table 2", "Cadence minus " + b, (adaptive, "on"), (b, "on"))
    for flag in ("off", "on"):
        for b in schedules[:2]:
            add(
                "Table 3",
                "Early release " + flag + ", " + adaptive + " minus " + b,
                (adaptive, flag),
                (b, flag),
            )
    for b in schedules:
        add("Table 3", b + ", early release on minus off", (b, "on"), (b, "off"))


def reencoding_comparisons():
    x = paired_scores(
        "figure-4-recordings.csv",
        ("training", "reencoding_at_WRITE", "setting"),
        ["segments", "comet_sum", "lag_sum_s", "lag_n"],
        lambda z, n: np.stack([100 * z[1] / z[0], z[2] / z[3]]),
    )
    for r in read("figure-4-settings.csv"):
        z = x[(r["training"], r["reencoding_at_WRITE"], r["setting"]), r["subset"]]
        np.testing.assert_allclose(
            z[:, 0], [float(r[m]) for m in ("COMET", "LongYAAL_s")], rtol=0, atol=1e-6
        )

    def mean5(training, flag):
        return np.mean([x[(training, flag, "L" + str(i)), "macro"] for i in range(1, 6)], axis=0)

    for name, delta in [
        (
            "Dual, WRITE re-encoding on minus off",
            mean5("Dual", "on") - mean5("Dual", "off"),
        ),
        (
            "Single, WRITE re-encoding on minus off",
            mean5("Single", "on") - mean5("Single", "off"),
        ),
        (
            "WRITE re-encoding on, Dual minus Single",
            mean5("Dual", "on") - mean5("Single", "on"),
        ),
    ]:
        for i, m in enumerate(("COMET", "LongYAAL_s")):
            contrast("Figure 4", "macro over L1-L5", name, m, delta[i])


if __name__ == "__main__":
    main_comparisons()
    trajectory_comparisons()
    reencoding_comparisons()
    with Path("paired-intervals.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(intervals[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(intervals)
    print("Wrote", len(intervals), "pointwise paired bootstrap intervals.")
