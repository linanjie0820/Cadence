"""Export the original sampled translations for exactly the retained streaming clips."""

import argparse
import json
from pathlib import Path
import unicodedata

from trajectories.prepare import convert
from trajectories.ref_trajectory import LANGUAGES


def export(candidates, streaming, destination):
    """Join by sample ID in streaming-manifest order, verifying each audio slice."""
    candidates = Path(candidates).resolve()
    destination = Path(destination).resolve()
    if candidates == destination:
        raise ValueError("Choose a different path for the offline manifest")
    offsets = {}
    with candidates.open("rb") as stream:
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line:
                break
            key = json.loads(line)["sample_id"]
            if key in offsets:
                raise ValueError(f"Duplicate candidate ID {key}")
            offsets[key] = position

        def original(row):
            key = row["sample_id"]
            if key not in offsets:
                raise ValueError(f"Missing original translation for {key}")
            stream.seek(offsets[key])
            raw = json.loads(stream.readline())
            path = (candidates.parent / raw["audio_path"]).resolve()
            if (
                path != (destination.parent / row["audio_path"]).resolve()
                or raw.get("start_sample", 0) != row.get("start_sample", 0)
                or raw["num_samples"] != row["num_samples"]
                or raw.get("sample_rate", 16000) != row.get("sample_rate", 16000)
                or LANGUAGES[raw["language"]]
                != (row["source_language"], row["target_language"])
                or raw.get("recording_id") != row.get("recording_id")
            ):
                raise ValueError(f"Clip identity mismatch for {key}")
            target = unicodedata.normalize("NFC", raw["translation"].strip())
            if not target:
                raise ValueError(f"Empty sampled translation for {key}")
            keys = [
                "sample_id",
                "recording_id",
                "audio_path",
                "start_sample",
                "num_samples",
                "sample_rate",
                "source_language",
                "target_language",
            ]
            return dict({k: row[k] for k in keys if k in row}, target_text=target)

        return convert(streaming, destination, original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("streaming", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(
        f"Wrote {export(args.candidates, args.streaming, args.destination)} offline clips"
    )


if __name__ == "__main__":
    main()
