"""Rebuild the reported update continuity points, including the two-character check."""

import gzip
import json
from collections import defaultdict

import numpy as np
from bootstrap import DRAWS, PANELS, SEED, open_numeric, read
from check_timing import close


def valid_indices(counts, minimum):
    # Merge consecutive visible updates until at least 'minimum' new
    # alphanumeric characters have arrived. A short terminal remainder
    # contributes to the final wait without creating another update.
    emitted = []
    n = 0
    for i, k in enumerate(counts):
        n += k
        if n >= minimum:
            emitted.append(i)
            n = 0
    return emitted


def pwr(gaps, cutoff):
    return np.maximum(gaps - cutoff, 0).sum() * 100.0 / gaps.sum()


def check():
    sizes = read("update-size-recordings.csv")
    points = {(r["system"], r["setting"], r["subset"], int(r["record"])): r for r in sizes}
    assert len(points) == len(sizes) == 1539
    sensitivity = read("pwr-sensitivity.csv")
    thresholds = np.array([round(float(r["threshold_s"]) * 100) for r in sensitivity])
    group = defaultdict(dict)
    with (
        open_numeric("update-events.jsonl.gz") as z,
        gzip.open(z, "rt", encoding="utf8") as f,
    ):
        for s in f:
            e = json.loads(s)
            m, k, t, i = [e[n] for n in ("system", "setting", "subset", "record")]
            r = points.pop((m, k, t, i))
            counts = e["alphanumeric_counts"]
            active = np.array(e["active_frames_10ms"])
            elapsed = np.array(e["elapsed_samples_16kHz"])
            assert len(active) == len(elapsed) == len(counts) + 1 and min(counts) >= 1
            js = valid_indices(counts, 2)
            times = np.cumsum(active)
            merged = np.diff([0, *times[js], times[-1]])
            assert merged.sum() == active.sum()
            gap95 = np.percentile(elapsed[1:-1], 95) / 16000
            ordinary = pwr(active, 240)
            strict = pwr(merged, 240)
            close(
                [len(counts), counts.count(1), len(js), ordinary, strict],
                [
                    r[x]
                    for x in (
                        "updates",
                        "single_character_updates",
                        "updates_min2",
                        "PWR_pct",
                        "PWR_min2_pct",
                    )
                ],
            )
            group[m, k, t][i] = np.array(
                [gap95, ordinary, strict] + [pwr(active, h) for h in thresholds]
            )
    assert not points
    out = {}
    for p in read("figures-3-and-6.csv"):
        m, k, t = p["system"], p["setting"], p["subset"]
        g = group[m, k, t]
        assert set(g) == set(range(PANELS[t]))
        z = np.mean(list(g.values()), axis=0)
        close(z[:2], [p["GapP95_s"], p["PWR_pct"]])
        out.setdefault((m, k), {})[t] = z
    assert len(out) == 27
    for settings in out.values():
        settings["macro"] = np.mean([settings[t] for t in PANELS], axis=0)
    for r in read("update-size.csv"):
        k = r["system"], r["setting"]
        close([r["PWR_pct"], r["PWR_min2_pct"]], out[k][r["subset"]][1:3])
    baselines = [p for p in out if not p[0].startswith("Cadence ")]
    assert len(baselines) == 17
    best = {t: min(out[k][t][2] for k in baselines) for t in [*PANELS, "macro"]}
    best_pair = min(baselines, key=lambda k: out[k]["macro"][2])
    for idx, r in enumerate(sensitivity):
        arr = np.array([out[k]["macro"][3 + idx] for k in baselines])
        assert abs(float(r["baseline_macro_PWR_pct"]) - arr.min()) < 1e-6
        for size in ("30B", "1.7B"):
            key = "Cadence " + size, "L2"
            assert abs(float(r["PWR_pct_" + size + "_L2"]) - out[key]["macro"][3 + idx]) < 1e-6
            hits = sum(
                out[key][t][3 + idx] < min(out[k][t][3 + idx] for k in baselines) for t in PANELS
            )
            assert hits == int(r["wins_vs_all_17_of_4_settings_" + size])
    for size in ("30B", "1.7B"):
        key = "Cadence " + size, "L2"
        assert all(out[key][t][2] < best[t] for t in PANELS)
        rng = np.random.default_rng(SEED)
        draws = []
        for t, n in PANELS.items():
            a, b = [
                np.array([group[k[0], k[1], t][i][2] for i in range(n)]) for k in (key, best_pair)
            ]
            sample = rng.integers(n, size=(DRAWS, n))
            draws.append([a[sample].mean(axis=1), b[sample].mean(axis=1)])
        a, b = np.mean(draws, axis=0)
        reduction = 100 * (1 - out[key]["macro"][2] / best["macro"])
        ci = np.percentile(100 * (1 - a / b), [2.5, 97.5])
        print(
            key,
            "two-character PWR",
            round(out[key]["macro"][2], 5),
            "external minimum",
            best_pair,
            round(best["macro"], 5),
            "relative reduction and 95% CI (%)",
            np.round([reduction, *ci], 3),
        )
    print("Checked 108 main points, the two-character rule and 11 waiting thresholds.")


if __name__ == "__main__":
    check()
