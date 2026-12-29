"""Generate block flags in a separate FireRedVAD environment."""

import argparse
import contextlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--vad-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from .translate import audio_blocks
    from .activity import BlockVAD

    with contextlib.redirect_stdout(sys.stderr):
        detector = BlockVAD(args.vad_dir)
        flags = [detector.detect(x) for x in audio_blocks(args.audio)]
    with args.output.open("x", encoding="utf8") as f:
        json.dump(flags, f)


if __name__ == "__main__":
    main()
