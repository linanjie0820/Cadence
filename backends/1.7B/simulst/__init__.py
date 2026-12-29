"""Cadence 1.7B with shared support modules."""

from pathlib import Path

SIZE = "1.7B"
__path__.append(str(Path(__file__).resolve().parents[2] / "common" / "simulst"))
