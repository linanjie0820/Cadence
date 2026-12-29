"""Cadence 30B with shared support modules."""

from pathlib import Path

SIZE = "30B"
__path__.append(str(Path(__file__).resolve().parents[2] / "common" / "simulst"))
