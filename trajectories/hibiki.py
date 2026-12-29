"""Cadence's text-only reconstruction of the Hibiki timing rule."""

from bisect import bisect_left
from itertools import accumulate
import math
import unicodedata

import numpy as np

from trajectories.ref_trajectory import HOP, RATE


def smooth_peaks(raw):
    """Correct a strictly isolated late peak from two neighbours on each side.

    This five-word smoother is the reconstruction used in the Cadence experiments.
    It reads the original sequence throughout a single pass.
    """
    smoothed = list(raw)
    for j in range(1, len(raw) - 1):
        neighbours = [k for k in range(max(0, j - 2), min(len(raw), j + 3)) if k != j]
        total = sum(
            max(0.0, raw[b] - raw[a]) for a, b in zip(neighbours, neighbours[1:])
        )
        mean_wait = total / (neighbours[-1] - neighbours[0])
        excess = raw[j] - max(raw[k] for k in neighbours)
        if excess > 0.25 * mean_wait:
            smoothed[j] = raw[j - 1] + (raw[j + 1] - raw[j - 1]) / 2
    return smoothed


def delayed_times(row, matrix):
    widths = [len(w["scored_token_indices"]) for w in row["target_words"]]
    indices = (np.diff(matrix, axis=0) / widths).argmax(axis=0)
    peaks = [row["source_words"][i]["end"] for i in indices]
    return [t + 2.0 for t in accumulate(smooth_peaks(peaks), max)]


def word_turns(row, samples, times):
    """Route strict overflow to the separate EOF turn before rounding to ticks."""
    eof = (samples + HOP - 1) // HOP + 1
    parts = []
    for time, word in zip(times, row["target_words"], strict=True):
        frame = min(samples, math.ceil(time * RATE - 1e-7))
        tick = eof if time > row["duration"] else max(1, (frame + HOP - 1) // HOP)
        if parts and parts[-1][0] == tick:
            parts[-1][1] += word["text"]
        else:
            parts.append([tick, word["text"]])

    parts[0][1] = parts[0][1].lstrip()
    parts[-1][1] = parts[-1][1].rstrip()
    target = unicodedata.normalize("NFC", row["translation"].strip())
    writes = [
        [tick, unicodedata.normalize("NFC", text)] for tick, text in parts if text
    ]
    if "".join(text for _, text in writes) != target:
        # A combining sequence crosses a boundary. Wait for the complete grapheme.
        import regex

        ends = list(accumulate(len(text) for _, text in parts))
        writes = []
        for match in regex.finditer(r"\X", "".join(text for _, text in parts)):
            tick = parts[bisect_left(ends, match.end())][0]
            text = unicodedata.normalize("NFC", match.group())
            if writes and writes[-1][0] == tick:
                writes[-1][1] += text
            else:
                writes.append([tick, text])
    suffix = writes.pop()[1] if writes and writes[-1][0] == eof else ""
    return writes, suffix
