"""Fit the 24-unit speech onset head on labeled training clips in a Cadence cache.

Supply JSONL rows like {"sample_id":"clip-1","speech":[0.0,0.5,1.0]}.
Each value labels one complete 400 ms block. Omit the partial final block.
Only listed clips are used. Exclude validation and test recordings yourself.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOP = 6400


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_labels(lines):
    labels = {}
    for line_no, line in enumerate(lines, 1):
        row = json.loads(line)
        key, speech = row["sample_id"], row["speech"]
        if not isinstance(key, str) or not key.strip() or key in labels:
            raise ValueError(f"Invalid or duplicate sample_id on line {line_no}")
        if not isinstance(speech, list) or any(
            type(v) not in (float, int) or not 0 <= v <= 1 for v in speech
        ):
            raise ValueError(f"Expected speech probabilities in [0, 1] for {key}")
        labels[key] = speech
    if sum(map(len, labels.values())) < 2:
        raise ValueError("Need at least two complete blocks to estimate sample variance")
    return labels


def vectors(samples):
    frames = (samples + 159) // 160
    return frames // 100 * 13 + (frames % 100 + 7) // 8


def training_data(run, labels):
    import torch
    import yaml
    from inference.activity import pool

    views = run / "views"
    manifest = run / "prepared" / "train.jsonl"
    index = views / "verified.json"
    binding = views / "binding.json"
    cfg = yaml.safe_load((run / "train.yaml").read_bytes())
    if digest(index) != cfg["training"]["native_views"]["sha"]:
        raise ValueError("View index checksum mismatch")
    cache = json.loads(index.read_bytes())
    meta = json.loads(binding.read_bytes())
    if (
        digest(binding) != cache["binding"]
        or meta["count"] != len(cache["items"])
        or digest(manifest) != meta["inputs"]["prepared"]["train.jsonl"]
    ):
        raise ValueError("Cache binding or training manifest mismatch")
    missing = labels.keys() - cache["items"].keys()
    if missing:
        raise ValueError(f"Unknown training sample_id {min(missing)}")

    total = sum(map(len, labels.values()))
    features = torch.empty((total, 4096), dtype=torch.float32)
    target = torch.empty(total, dtype=torch.float32)
    at = 0
    seen = set()
    with manifest.open("rb") as stream:
        for row in map(json.loads, stream):
            key = row["sample_id"]
            if key not in labels:
                continue
            if key in seen:
                raise ValueError(f"Duplicate training clip {key}")
            seen.add(key)
            samples = row["num_samples"]
            speech = labels[key]
            if len(speech) != samples // HOP:
                raise ValueError(f"{key} requires {samples // HOP} complete-block labels")
            rel, checksum, n = cache["items"][key]
            path = (views / rel).resolve()
            if not path.is_relative_to(views) or digest(path) != checksum:
                raise ValueError(f"Invalid cached archive for {key}")
            with np.load(path, allow_pickle=False) as archive:
                if str(archive["key"]) != key or str(archive["binding"]) != cache["binding"]:
                    raise ValueError(f"Cache identity mismatch for {key}")
                raw = archive["raw"]
            if n != vectors(samples) or raw.shape != (n, 2048) or raw.dtype != np.int16:
                raise ValueError(f"Invalid raw acoustic vectors for {key}")
            x = torch.from_numpy(raw).view(torch.bfloat16)
            target[at : at + len(speech)] = torch.tensor(speech, dtype=torch.float32)
            for tick in range(len(speech)):
                lo, hi = vectors(tick * HOP), vectors((tick + 1) * HOP)
                features[at] = pool(x[lo:hi])
                at += 1
            if not torch.isfinite(features[at - len(speech) : at]).all():
                raise ValueError(f"Non-finite acoustic features for {key}")
    if at != total or seen != labels.keys():
        raise ValueError("Incomplete training cache")
    return features, target


def fit(features, labels, output):
    import torch
    from safetensors.torch import save
    from inference.activity import net, restore

    torch.set_num_threads(4)
    stdev, mean = torch.std_mean(features, dim=0)
    gain = stdev.clamp(min=0.001).reciprocal()
    probe = features[:16].clone()
    features.sub_(mean).mul_(gain).clamp_(-6, 6)
    target = ((labels - 0.02) / 0.38).clamp(0, 1)
    torch.manual_seed(9413)
    head = net(24)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.03)
    generator = torch.Generator().manual_seed(6825)
    for epoch in range(7):
        losses = []
        for idx in torch.randperm(len(target), generator=generator).split(1024):
            logits = head(features[idx]).flatten()
            y = target[idx]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, y, weight=1 + (1 - y)
            )
            if not torch.isfinite(loss):
                raise ValueError("Non-finite onset loss")
            losses.append(loss.item())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch + 1}/7, mean batch loss {np.mean(losses):.5f}", flush=True)

    head.eval()
    payload = save({**head.state_dict(), "m": mean.contiguous(), "g": gain.contiguous()})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as out:
        out.write(payload)
    score = restore(output, "cpu")
    with torch.no_grad():
        expected = head(features[: len(probe)]).squeeze(-1).sigmoid()
        torch.testing.assert_close(score(probe), expected)
    print(f"Verified {output} on {len(probe)} blocks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", required=True, type=Path, help="Output directory of streaming precompute.py"
    )
    parser.add_argument(
        "--labels", required=True, type=Path, help="Training-only speech labels in JSONL"
    )
    parser.add_argument("--output", required=True, type=Path, help="New .safetensors file")
    args = parser.parse_args()
    if args.output.suffix != ".safetensors" or args.output.exists():
        parser.error("--output must be a new .safetensors path")
    with args.labels.open(encoding="utf8") as stream:
        labels = read_labels(stream)
    sys.path.insert(0, str(ROOT))
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    features, target = training_data(args.run.resolve(), labels)
    print(f"Training on {len(features)} complete blocks from {len(labels)} clips", flush=True)
    fit(features, target, args.output)


if __name__ == "__main__":
    main()
