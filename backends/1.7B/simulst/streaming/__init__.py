"""Resolve backend-specific modules first, then shared streaming code."""

from pathlib import Path

__path__.append(str(Path(__file__).resolve().parents[3] / "common" / "simulst" / "streaming"))
