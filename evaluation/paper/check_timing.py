"""Recalculate the displayed-text replay and separate calibration with NumPy.

Run python check_timing.py in this directory. This checks the supplied files
without changing them. Record numbers are local to each experiment.
"""

from collections import defaultdict

import numpy as np
from bootstrap import DRAWS, PANELS, SEED, read


def close(x, y):
    np.testing.assert_allclose(np.array(x, float), np.array(y, float), atol=1e-8, rtol=0)


def replay():
    intervals = defaultdict(list)
    for r in read("display-gaps.csv"):
        k = (r["model"], r["subset"], int(r["record"]), r["display"])
        assert int(r["gap_index"]) == len(intervals[k])
        intervals[k].append([int(r["elapsed_samples_16kHz"]), int(r["active_frames_10ms"])])
    pairs = defaultdict(list)
    expected = {(r["model"], r["metric"]): r for r in read("display-timing.csv")}
    assert len(expected) == 16
    observed = {}
    for r in read("display-timing-recordings.csv"):
        m, t, i = r["model"], r["subset"], int(r["record"])
        s = [i]
        n = []
        g = []
        for label, suffix in [("observed", ""), ("deferred", "_deferred")]:
            spans = np.array(intervals.pop((m, t, i, label)))
            assert len(spans) == int(r["updates" + suffix]) + 1
            n.append(spans.sum(axis=0))
            # Duration of the first and last wait contributes to PWR only.
            pwr = np.maximum(spans[:, 1] - 240, 0).sum() * 100.0 / spans[:, 1].sum()
            gap = np.percentile(spans[1:-1, 0], 95) / 16000
            close([gap, pwr], [r["GapP95" + suffix + "_s"], r["PWR" + suffix + "_pct"]])
            s.append(pwr)
            g.append(gap)
            if not suffix:
                for row in read("pwr-sensitivity.csv"):
                    d = round(100 * float(row["threshold_s"]))
                    point = np.maximum(spans[:, 1] - d, 0).sum() * 100.0 / spans[:, 1].sum()
                    observed.setdefault((m, t, d), []).append(point)
        assert np.array_equal(n[0], n[1])
        assert 0 <= int(r["updates"]) - int(r["updates_deferred"]) <= int(r["early_releases"])
        pairs[m, t].append(s + [float(r["SimulS2ST_Omni_L2_PWR_pct"])] + g)
    assert not intervals
    for m in ["Cadence 30B", "Cadence 1.7B"]:
        slots = []
        for t, n in PANELS.items():
            v = np.array(sorted(pairs[m, t]))
            assert np.array_equal(v[:, 0], np.arange(n))
            slots.append(v[:, 1:])
        rng = np.random.default_rng(SEED)
        draws = np.mean(
            [s[rng.integers(len(s), size=(DRAWS, len(s)))].mean(axis=1) for s in slots],
            axis=0,
        )
        x = np.vstack((np.mean([s.mean(axis=0) for s in slots], axis=0), draws))
        for label, v in [
            ("PWR with early display (percent)", x[:, 0]),
            ("PWR with deferred display (percent)", x[:, 1]),
            ("PWR of SimulS2ST-Omni L=2 (percent)", x[:, 2]),
            (
                "PWR reduction with deferred display over SimulS2ST-Omni L=2 (percent relative)",
                100 * (1 - x[:, 1] / x[:, 2]),
            ),
            (
                "PWR reduction with deferred display over SimulS2ST-Omni L=2 (percentage points)",
                x[:, 2] - x[:, 1],
            ),
            ("PWR reduction from early display (percentage points)", x[:, 1] - x[:, 0]),
            ("Gap P95 with early display (s)", x[:, 3]),
            ("Gap P95 with deferred display (s)", x[:, 4]),
        ]:
            r = expected.pop((m, label))
            close(
                [v[0], *np.percentile(v[1:], [2.5, 97.5])],
                [r[j] for j in ("estimate", "lower_95", "upper_95")],
            )
        for r in read("pwr-sensitivity.csv"):
            d = round(float(r["threshold_s"]) * 100)
            y = np.mean([np.mean(observed[m, t, d]) for t in PANELS])
            assert abs(y - float(r["PWR_pct_" + m.split()[1] + "_L2"])) < 1e-6
        print(
            m,
            "PWR with observed and deferred display, then baseline (%)",
            np.round(x[0, :3], 4),
        )
    assert not expected


def calibration():
    fields = (
        "record",
        "segments",
        "comet_sum",
        "lag_sum_s",
        "lag_n",
        "PWR_pct",
        "GapP95_s",
    )
    data = defaultdict(list)
    for r in read("separate-calibration-recordings.csv"):
        data[r["schedule"], r["subset"]].append([float(r[i]) for i in fields])

    def score(z):
        x = z.sum(axis=-2)
        return np.stack(
            [
                x[..., 3] / x[..., 4],
                x[..., 5] / z.shape[-2],
                x[..., 6] / z.shape[-2],
                100 * x[..., 2] / x[..., 1],
            ],
            axis=-1,
        )

    rng = np.random.default_rng(SEED)
    means = []
    samples = []
    for t, n in PANELS.items():
        a, f = [np.array(sorted(data[k, t])) for k in ("Adaptive Scheduling", "Fixed Spacing")]
        assert len(a) == n and np.array_equal(a[:, :2], f[:, :2])
        indices = rng.integers(n, size=(DRAWS, n))
        means.append([score(a), score(f)])
        samples.append(score(a[indices]) - score(f[indices]))
    q = np.mean(means, axis=0)
    lo, hi = np.percentile(np.mean(samples, axis=0), [2.5, 97.5], axis=0)
    for i, r in enumerate(read("separate-calibration-contrasts.csv")):
        close(
            [q[0, i], q[1, i], q[0, i] - q[1, i], lo[i], hi[i]],
            [r[f] for f in ("adaptive", "fixed", "difference", "lower_95", "upper_95")],
        )
    for r in read("separate-calibration.csv"):
        j = int(r["trajectory"] == "Fixed Spacing")
        close(q[j, :2], [r["test_LongYAAL_s"], r["test_PWR_pct"]])
    print("Separate calibration (adaptive then fixed, LongYAAL/PWR/Gap P95/COMET)")
    print(np.round(q, 5))


if __name__ == "__main__":
    replay()
    calibration()
    print("All timing checks passed.")
