"""Check the release on CPU without downloading checkpoints or recordings."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, "-B", "-X", "utf8", *args], cwd=ROOT, check=True)


if __name__ == "__main__":
    for directory in ("trajectories", "inference", "evaluation"):
        run("-m", "unittest", "discover", "-s", directory)
    with TemporaryDirectory() as d:
        example = Path(d) / "scored.jsonl"
        run("-m", "trajectories.example", "--output", str(example))
        run("-m", "trajectories.prepare", str(example), str(Path(d) / "train.jsonl"))
        run("evaluation/score.py", "evaluation/example/events.jsonl")
    print("Cadence CPU smoke checks passed.")
