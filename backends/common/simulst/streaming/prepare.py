"""Audio clock and artifact integrity helpers."""

import hashlib

RATE = 16000
HOP = 6400
HISTORY = 128000


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def vectors(samples):
    frames = (samples + 159) // 160
    return frames // 100 * 13 + (frames % 100 + 7) // 8
