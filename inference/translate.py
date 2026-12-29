"""Translate one recording as an uninterrupted stream, emitting a single JSON record."""

import argparse
import contextlib
import json
import math
from pathlib import Path
import sys
import time

from .policy import BIASES

ROOT = Path(__file__).resolve().parents[1]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("1.7B", "30B"), default="1.7B")
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Cadence streaming checkpoint directory"
    )
    parser.add_argument(
        "--base", type=Path, help="Original Qwen3-Omni Thinker directory for the 30B adapter"
    )
    parser.add_argument("--audio", type=Path, required=True, help="16 kHz mono or stereo recording")
    parser.add_argument("--source", choices=("en", "zh"), required=True)
    parser.add_argument("--sample-id", help="Defaults to the filename stem")
    parser.add_argument("--output", type=Path, help="New JSONL file. Defaults to stdout")
    onset = parser.add_mutually_exclusive_group(required=True)
    onset.add_argument("--onset", type=Path, help="External 24-unit speech onset head")
    onset.add_argument(
        "--activity-only",
        action="store_true",
        help="Demo mode. Require three active chunks in the last four without the onset head.",
    )
    vad = parser.add_mutually_exclusive_group(required=True)
    vad.add_argument("--vad-dir", type=Path, help="FireRed Stream-VAD model directory")
    vad.add_argument("--flags", type=Path, help="JSON list of causal block activity booleans")
    parser.add_argument(
        "--trees", type=Path, help="External early-release ensemble (.json or .json.gz)"
    )
    parser.add_argument(
        "--no-early-release",
        action="store_true",
        help="Disable early commits. Pass --trees to retain the shadow scoring cost.",
    )
    level = parser.add_mutually_exclusive_group()
    level.add_argument("--level", choices=[f"L{i}" for i in range(1, 6)], default="L3")
    level.add_argument(
        "--bias",
        type=float,
        help="Override initial WRITE bias, e.g. 0 for the trajectory comparison",
    )
    parser.add_argument("--reencode", choices=("write", "fixed", "off"), default="write")
    parser.add_argument(
        "--accelerated", action="store_true", help="Use the optional A800-specific Omni kernels"
    )
    args = parser.parse_args()
    if args.size == "30B" and not args.base:
        parser.error("30B requires --base")
    if args.size == "1.7B" and (args.accelerated or args.base):
        parser.error("--base and --accelerated are only for 30B")
    if not args.no_early_release and not args.trees:
        parser.error("Supply --trees or explicitly select --no-early-release")
    if args.bias is None:
        args.bias = BIASES[int(args.level[1]) - 1]
    if not math.isfinite(args.bias):
        parser.error("Expected a finite WRITE bias")
    if args.output and args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    return args


def audio_blocks(path):
    import soundfile as sf

    with sf.SoundFile(path) as f:
        if f.samplerate != 16000 or f.channels not in (1, 2) or not len(f):
            raise ValueError("Supply nonempty 16 kHz mono or stereo input")
        while True:
            x = f.read(6400, dtype="float32")
            if not len(x):
                return
            yield x.mean(axis=1) if x.ndim == 2 else x


def setup(args):
    import torch
    import yaml
    from . import activity, preview
    from .lexicon import Prefer

    back = ROOT / "backends" / args.size
    if (
        "simulst" in sys.modules
        and Path(sys.modules["simulst"].__file__).resolve().parent != back / "simulst"
    ):
        raise RuntimeError("Load one Cadence backend per interpreter")
    sys.path.insert(0, str(back))
    from simulst.streaming.model import load_streaming_model
    from .session import CadenceSession

    if not torch.cuda.is_available():
        raise RuntimeError("Full model inference requires a CUDA device")
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    for name in ("decision.json", "decision.safetensors"):
        if not (args.checkpoint / name).is_file():
            raise FileNotFoundError(args.checkpoint / name)
    cfg = yaml.safe_load((ROOT / "inference" / (args.size + ".yaml")).read_text(encoding="utf-8"))
    cfg["model"]["path"] = str(args.checkpoint.resolve())
    if args.base:
        cfg["model"]["base_path"] = str(args.base.resolve())
    target = "zh" if args.source == "en" else "en"
    cfg["task"].update(source_language=args.source, target_language=target)
    onset = activity.restore(args.onset, device) if args.onset else None
    trees = preview.load_parameters(args.trees) if args.trees else None
    net = load_streaming_model(cfg, device, for_training=False)
    net.eval()
    if args.accelerated:
        from .accelerated import route_vgraph, cache_speed, attn_speed, look_speed

        if torch.cuda.get_device_capability() != (8, 0):
            raise RuntimeError("The optional kernels require an SM80 GPU")
        if not route_vgraph.check(net)["exact"]:
            raise RuntimeError("Omni expert dispatch did not match native inference")
        route_vgraph.install(net)
        cache_speed.install(net, "full")
        attn_speed.install(net, "graph")
        look_speed.install(net, True)
    guard = Prefer(target, "bounded", device, net.processor.tokenizer)
    return CadenceSession(
        net,
        cfg,
        source=args.source,
        bias=args.bias,
        mode=args.reencode,
        onset=onset,
        lexical_guard=guard,
        trees=trees,
        early_release=not args.no_early_release,
    )


def translate(args, *, session=None, limit=None):
    from itertools import islice
    import torch
    from .activity import BlockVAD

    detector = BlockVAD(args.vad_dir) if args.vad_dir else None
    flags = json.loads(args.flags.read_text(encoding="utf-8")) if args.flags else None
    if args.flags and (not isinstance(flags, list) or not all(type(v) is bool for v in flags)):
        raise ValueError("Expected one JSON boolean per block")
    session = setup(args) if session is None else session
    events = []
    counts = dict(READ=0, WRITE=0, EARLY=0, EOF=0)
    processing = 0.0

    def step(fn, *inputs):
        nonlocal processing
        start = time.perf_counter()
        text = fn(*inputs)
        torch.cuda.synchronize()
        processing += time.perf_counter() - start
        counts[session.action] += 1
        if text:
            events.append({"t": session.received / 16, "text": text, "action": session.action})

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        torch.cuda.synchronize()
        for idx, pcm in enumerate(islice(audio_blocks(args.audio), limit)):
            if flags is not None and idx >= len(flags):
                raise ValueError("Not enough activity flags")
            step(session.push, pcm, detector.detect(pcm) if detector else flags[idx])
        if limit is None and flags is not None and len(flags) != session.step_id:
            raise ValueError("Too many activity flags")
        step(session.finish)
    duration = session.received / 16000
    if "".join(e["text"] for e in events) != session.text:
        raise RuntimeError("The public and committed translations disagree")
    return dict(
        sample_id=args.sample_id or args.audio.stem,
        source_language=args.source,
        target_language="zh" if args.source == "en" else "en",
        duration=duration,
        model_size=args.size,
        initial_WRITE_bias=args.bias,
        reencoding=args.reencode,
        early_release=not args.no_early_release,
        onset_head=bool(args.onset),
        score_previews=bool(args.trees),
        accelerated=args.accelerated,
        processing_s=processing,
        RTF=processing / duration,
        counts=counts,
        events=events,
        prediction=session.text,
    )


def main():
    args = arguments()
    with contextlib.redirect_stdout(sys.stderr):
        record = translate(args)
    line = json.dumps(record, ensure_ascii=False, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf8") as f:
            f.write(line + "\n")
    else:
        print(line)


if __name__ == "__main__":
    main()
