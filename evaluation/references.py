"""Convert aligned sentence timing YAML plus parallel texts to reference JSONL."""

import argparse
import json
from math import isfinite
from pathlib import Path


def convert(segments, source, reference, ids):
    if not isinstance(segments, list) or not segments:
        raise ValueError("Expected a nonempty YAML sequence")
    files = {segment["wav"] for segment in segments}
    if ids is None:
        ids = {name: Path(name).stem for name in files}
    if (
        set(ids) != files
        or any(not isinstance(sid, str) or not sid.strip() for sid in ids.values())
        or len(set(ids.values())) != len(files)
    ):
        raise ValueError("Expected one unique sample ID per wav")
    result = {}
    for i, (row, src, ref) in enumerate(
        zip(segments, source, reference, strict=True), 1
    ):
        key = ids[row["wav"]]
        out = result.setdefault(key, [])
        start = row["offset"]
        duration = row["duration"]
        if (
            not all(type(x) in (float, int) and isfinite(x) for x in [start, duration])
            or start < 0
            or duration <= 0
            or not src.strip()
            or not ref.strip()
            or out
            and start * 1000 <= out[-1]["offset_ms"]
        ):
            raise ValueError(f"Invalid time, order or text on line {i} for {key}")
        out.append(
            {
                "offset_ms": start * 1000,
                "duration_ms": duration * 1000,
                "source": src.strip(),
                "reference": ref.strip(),
            }
        )
    return [{"sample_id": key, "segments": rows} for key, rows in result.items()]


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--segments",
        required=True,
        type=Path,
        help="YAML rows with wav, offset and duration in seconds",
    )
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument(
        "--ids",
        type=Path,
        help="Optional JSON map from exact wav values to prediction IDs",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    def text(path):
        return path.read_text(encoding="utf-8-sig")

    rows = convert(
        yaml.safe_load(text(args.segments)),
        text(args.source).splitlines(),
        text(args.reference).splitlines(),
        json.loads(text(args.ids)) if args.ids else None,
    )
    with args.output.open("x", encoding="utf8") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=out)


if __name__ == "__main__":
    main()
