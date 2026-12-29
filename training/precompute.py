"""Prepare a local Cadence training run from a JSONL manifest and a model directory."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def apply_profile(cfg, offline, args, world):
    """Keep paper training settings independent of cache extraction parallelism."""
    cfg["experiment"]["profile"] = args.profile
    tr = cfg["training"]
    if args.profile == "paper":
        import yaml

        recipe = yaml.safe_load((ROOT / "configs" / "paper.yaml").read_bytes())
        stage = recipe["offline" if offline else "streaming"]
        cfg["experiment"]["seed"] = recipe["seed"]
        cfg["runtime"]["world_size"] = recipe["world_size"]
        tr.update(
            epochs=stage["epochs"],
            micro_batch_size_per_gpu=stage["micro_batch_size_per_gpu"],
            expected_global_batch_size=stage["expected_global_batch_size"],
            gradient_accumulation_steps=recipe["gradient_accumulation_steps"],
        )
        for key in ("learning_rate", "shared_embedding_head_learning_rate"):
            tr["optimizer"][key] = recipe[key]
        tr["scheduler"] = dict(type=stage["scheduler"], warmup_ratio=recipe["warmup_ratio"])
        if "min_lr_rate" in stage:
            tr["scheduler"]["min_lr_rate"] = stage["min_lr_rate"]
    else:
        workers = world if args.train_world_size is None else args.train_world_size
        default_batch = 1 if workers == 1 else tr["micro_batch_size_per_gpu"]
        batch = default_batch if args.batch is None else args.batch
        accumulation = 1 if args.accumulation is None else args.accumulation
        if min(batch, workers, accumulation) < 1:
            raise ValueError("Batch, accumulation and world size must be positive")
        cfg["runtime"]["world_size"] = workers
        tr.update(
            micro_batch_size_per_gpu=batch,
            gradient_accumulation_steps=accumulation,
            expected_global_batch_size=workers * batch * accumulation,
        )


def index_manifest(src, prepared, streaming, trajectory="adaptive"):
    import numpy as np

    prepared.mkdir()
    offsets, lengths, seen = [], [], set()
    with src.open("rb") as source, (prepared / "train.jsonl").open("wb") as out:
        for line, raw in enumerate(source, 1):
            row = json.loads(raw)
            sid = row["sample_id"]
            if not isinstance(sid, str) or not sid or sid in seen:
                raise ValueError(f"Missing or duplicate sample_id at line {line}")
            seen.add(sid)
            path = (src.parent / row["audio_path"]).resolve(strict=True)
            row["audio_path"] = str(path)
            row.setdefault("start_sample", 0)
            row.setdefault("sample_rate", 16000)
            n = row["num_samples"]
            if (
                row["sample_rate"] != 16000
                or type(n) is not int
                or n < 1
                or type(row["start_sample"]) is not int
                or row["start_sample"] < 0
                or (row["source_language"], row["target_language"])
                not in {("en", "zh"), ("zh", "en")}
                or not row["target_text"].strip()
            ):
                raise ValueError(f"Invalid audio interval or language pair for {sid}")
            if streaming:
                if row.setdefault("trajectory", "adaptive") != trajectory:
                    raise ValueError(f"Mixed trajectories at {sid}. Use one manifest per trajectory.")
                ticks = [tick for tick, text in row["writes"]]
                if (
                    (not ticks and (trajectory != "hibiki" or not row["eof_text"]))
                    or ticks != sorted(set(ticks))
                    or any(type(k) is not int or not 1 <= k <= (n + 6399) // 6400 for k in ticks)
                    or any(not text for _, text in row["writes"])
                    or "".join(text for _, text in row["writes"]) + row["eof_text"]
                    != row["target_text"]
                ):
                    raise ValueError(f"Invalid WRITE schedule for {sid}")
            offsets.append(out.tell())
            lengths.append(n)
            out.write(json.dumps(row, ensure_ascii=False).encode() + b"\n")
    if not offsets:
        raise ValueError("Manifest is empty")
    np.save(prepared / "train.idx.npy", np.asarray(offsets, dtype=np.int64))
    np.save(prepared / "train.lengths.npy", np.asarray(lengths, dtype=np.int64))
    return len(offsets)


def dump(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, ensure_ascii=False), encoding="utf8")


def extract(cfg, dataset, rank, world, device):
    import numpy as np
    import torch
    from simulst.data.audio import read_audio
    from simulst.streaming.block_causal import CachedAudio
    from simulst.streaming.chatml_batch import ChatMLCollator
    from simulst.streaming.prepare import sha, vectors
    from simulst.streaming.tick_native_view import schedule, layout
    from views import get

    root = Path(cfg["training"]["native_views"]["path"])
    binding = sha(root / "binding.json")
    folder = root / f"rank_{rank}"
    folder.mkdir()
    if cfg["model"].get("backend") == "qwen3_omni_lora":
        from omni_audio import encoder

        offline = encoder(Path(cfg["model"]["path"]), device)
    else:
        from simulst.modeling.offline import load_model

        offline = load_model(cfg, device, for_training=False)
        offline.eval()
    col = ChatMLCollator(offline.processor, cfg)
    items = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(rank, len(dataset), world):
            row = dataset[i]
            sid = row["sample_id"]
            ends, _ = schedule(row)
            ids, *_ = layout(col.plan(row), row, vectors, audit=True)
            if len(ids) > col.max_length:
                raise ValueError(f"{sid} exceeds {col.max_length} packed positions")
            wave = read_audio(row)
            raw, closed, _ = get(CachedAudio(offline), wave, {"write": set(ends)})
            write = closed["write"]
            n = vectors(len(wave))
            for tensor in (raw, write):
                if (
                    tensor.shape != (n, 2048)
                    or tensor.dtype != torch.bfloat16
                    or not torch.isfinite(tensor).all()
                ):
                    raise ValueError(f"Invalid acoustic views for {sid}")
            target = folder / f"r{i:08d}.npz"
            np.savez(
                target,
                binding=binding,
                key=sid,
                boundaries=np.asarray(ends, dtype=np.int64),
                raw=raw.contiguous().view(torch.int16).cpu().numpy(),
                write=write.contiguous().view(torch.int16).cpu().numpy(),
            )
            items[sid] = [target.relative_to(root).as_posix(), sha(target), n]
            if len(items) % 50 == 1:
                print(f"Rank {rank} encoded {len(items)} clips", flush=True)
    dump(root / f"rank_{rank}.json", items)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--size", required=True, choices=("1.7B", "30B"))
    ap.add_argument(
        "--offline", action="store_true", help="Prepare offline 1.7B translation training only"
    )
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path, help="A new directory")
    ap.add_argument("--profile", choices=("portable", "paper"), default="portable",
                    help="Paper fixes the training world size to 8, regardless of cache workers")
    ap.add_argument("--view", choices=("write", "raw"), help="Default training view (cache stores both)")
    ap.add_argument("--batch", type=int, help="Examples per GPU")
    ap.add_argument("--accumulation", type=int)
    ap.add_argument(
        "--train-world-size", type=int, help="Defaults to number of precompute processes"
    )
    args = ap.parse_args()
    if args.offline and args.size != "1.7B":
        ap.error("--offline only supports 1.7B")
    if args.offline and args.view:
        ap.error("--view requires streaming training")
    if args.profile == "paper" and any(
        v is not None for v in (args.batch, args.accumulation, args.train_world_size)
    ):
        ap.error("--profile paper fixes training world size, batch and accumulation")
    if not __debug__:
        ap.error("Run without Python optimization flags")
    sys.path.insert(0, str(ROOT / "backends" / args.size))
    import yaml
    import torch
    import torch.distributed as dist
    from simulst.data.dataset import IndexedDataset
    from simulst.streaming.artifacts import fingerprint
    from simulst.streaming.tick_due import grouping_mode
    from simulst.streaming.prepare import sha

    output = args.output.resolve()
    prepared = output / "prepared"
    root = output / "views"
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    size = "offline" if args.offline else args.size
    cfg = yaml.safe_load((ROOT / "configs" / f"{size}.yaml").read_bytes())
    cfg["experiment"].update(workspace=str(output), output_root=str(output))
    cfg["model"]["path"] = str(args.model.resolve(strict=True))
    cfg["data"].update(
        train_source=str(args.manifest.resolve(strict=True)), prepared_dir=str(prepared)
    )
    tr = cfg["training"]
    apply_profile(cfg, args.offline, args, world)
    trajectory = None
    if not args.offline:
        with args.manifest.open("rb") as source:
            first = source.readline()
        if not first:
            ap.error("Manifest is empty")
        trajectory = json.loads(first).get("trajectory", "adaptive")
        cfg["data"]["trajectory"] = trajectory
        tr["tick_due"]["mode"] = grouping_mode(trajectory)
        tr["native_views"].update(path=str(root), kind=args.view or "write")
    if world > 1:
        dist.init_process_group("gloo", timeout=timedelta(hours=24))

    def barrier():
        if world > 1:
            dist.barrier()

    try:
        if rank == 0:
            output.mkdir(parents=True)
            count = index_manifest(args.manifest.resolve(), prepared, not args.offline, trajectory)
            inputs = fingerprint(args.model, prepared)
            if not args.offline:
                root.mkdir()
                dump(
                    root / "binding.json",
                    dict(inputs=inputs, count=count, recipe="native_WRITE_raw", trajectory=trajectory),
                )
        barrier()
        if not args.offline:
            device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
            torch.cuda.set_device(device)
            extract(cfg, IndexedDataset(prepared / "train.jsonl"), rank, world, device)
            barrier()
            if rank == 0:
                items = {}
                for r in range(world):
                    items.update(json.loads((root / f"rank_{r}.json").read_bytes()))
                if len(items) != count:
                    raise ValueError("Missing or overlapping view shards")
                dump(root / "verified.json", dict(binding=sha(root / "binding.json"), items=items))
                tr["native_views"]["sha"] = sha(root / "verified.json")
        if rank == 0:
            path = output / "train.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf8")
            print(f"Prepared {count} examples. Training config at {path}")
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
