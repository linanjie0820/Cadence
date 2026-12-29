"""Compare ordered training manifests and summarize effective update labels."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path

from trajectories.ref_trajectory import HOP, pack, replay


def measure(packets, stats, phase):
    times = [k for k, text in packets if text]
    stats[phase + "_writes"] += len(times)
    stats[phase + "_gaps"] += max(0, len(times) - 1)
    stats[phase + "_long_gaps"] += sum(b - a > 6 for a, b in zip(times, times[1:]))


def audit(paths):
    stats = [Counter() for _ in paths]
    seen = set()
    names = []
    with ExitStack() as stack:
        streams = [stack.enter_context(path.open(encoding="utf8")) for path in paths]
        for lines in zip(*streams, strict=True):
            rows = list(map(json.loads, lines))
            key = rows[0]["sample_id"]
            if key in seen:
                raise ValueError(f"Repeated sample {key}")
            seen.add(key)
            styles = [row.get("trajectory", "adaptive") for row in rows]
            if not names:
                names = styles
            if styles != names or len(set(styles)) != len(styles):
                raise ValueError("Use a separate manifest for each trajectory")
            identities = set()
            tails = set()
            for path, row, counts, style in zip(
                paths, rows, stats, styles, strict=True
            ):
                identities.add(
                    (
                        row["sample_id"],
                        row.get("recording_id"),
                        row["source_language"],
                        row["target_language"],
                        row.get("sample_rate", 16000),
                        row.get("start_sample", 0),
                        row["num_samples"],
                        row["target_text"],
                        (path.parent / row["audio_path"]).resolve(),
                    )
                )
                if style in ("adaptive", "direct", "fixed"):
                    tails.add(row["eof_text"])
                n = (row["num_samples"] + HOP - 1) // HOP
                ticks = [k for k, text in row["writes"] if text]
                if (
                    len(ticks) != len(row["writes"])
                    or ticks != sorted(set(ticks))
                    or not all(1 <= k <= n for k in ticks)
                    or (not ticks and style != "hibiki")
                    or "".join(text for _, text in row["writes"]) + row["eof_text"]
                    != row["target_text"]
                ):
                    raise ValueError(f"Invalid writes for {key}")
                if style == "infini":
                    m = row["infini_multiplier"]
                    if (
                        row["eof_text"]
                        or m not in range(1, 13)
                        or any(k != n and k % m for k in ticks)
                    ):
                        raise ValueError(f"Incorrect chunk merge for {key}")
                plan = pack(row)
                history, _, _ = replay(row, dict(plan), n)
                counts["clips"] += 1
                counts["eof_only"] += int(not plan)
                measure(plan, counts, "before")
                measure(sorted(history.items()), counts, "after")
            if len(identities) != 1 or len(tails) > 1:
                raise ValueError(
                    f"Mismatched clip, translation or adaptive EOF split for {key}"
                )
    if not seen:
        raise ValueError("Empty manifest")
    return dict(zip(names, stats, strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    print(json.dumps(audit(parser.parse_args().paths), indent=2))
