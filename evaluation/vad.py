"""Offline FireRedVAD frame labels for PWR or training-only onset supervision."""

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def frame_count(samples):
    return max(0, (samples - 400) // 160 + 1)


def audio(row, root):
    import soundfile as sf

    with sf.SoundFile(root / row["audio_path"]) as stream:
        start = row.get("start_sample", 0)
        if type(start) is not int or not 0 <= start < len(stream):
            raise ValueError("Invalid start_sample")
        n = row.get("num_samples", len(stream) - start)
        if type(n) is not int or n < 400 or n + start > len(stream):
            raise ValueError("Expected at least one full frame within the audio file")
        if (
            stream.samplerate != 16000
            or row.get("sample_rate", 16000) != 16000
            or stream.channels not in (1, 2)
        ):
            raise ValueError("Expected 16 kHz mono or stereo")
        stream.seek(start)
        x = stream.read(n, dtype="float32")
        if x.ndim == 2:
            x = x.mean(axis=1)
        if len(x) != n or not np.isfinite(x).all():
            raise ValueError("Incomplete or nonfinite audio")
        return x


def features(front, x):
    pcm = np.clip(np.rint(x * 32768), -32768, 32767).astype("int16")
    feat = front.extract((pcm, 16000))[0].numpy()
    if (
        feat.dtype != np.float32
        or feat.shape != (frame_count(len(x)), 80)
        or not np.isfinite(feat).all()
    ):
        raise ValueError("Unexpected FireRedVAD feature shape, type or values")
    return feat


def session(model):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1
    return ort.InferenceSession(
        str(model), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def infer(model, feat):
    # Reset model context every 30,000 frames, matching the long-form experiments.
    scores = []
    for i in range(0, len(feat), 30000):
        part = feat[i : i + 30000]
        p = model.run(["probs"], {"feat": part[None]})[0]
        if (
            p.shape != (1, len(part), 1)
            or p.dtype != np.float32
            or not ((p >= 0) & (p <= 1)).all()
        ):
            raise ValueError(
                "Expected one finite FireRedVAD speech posterior in [0,1] per frame"
            )
        scores.append(p[0, :, 0])
    return np.concatenate(scores)


def worker(model):
    """Serve a second environment over private pipes, without temporary features."""
    net = session(model)
    while line := sys.stdin.buffer.readline():
        n = int(line)
        data = sys.stdin.buffer.read(n * 80 * 4)
        y = infer(net, np.frombuffer(data, dtype=np.float32).reshape(n, 80))
        sys.stdout.buffer.write(y.tobytes())
        sys.stdout.buffer.flush()


@contextlib.contextmanager
def detector(model, executable):
    if not executable:
        net = session(model)
        yield lambda x: infer(net, x)
        return
    with subprocess.Popen(
        [str(executable), "-B", str(Path(__file__).resolve()), "--worker", str(model)],
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as child:

        def score(x):
            child.stdin.write(f"{len(x)}\n".encode())
            child.stdin.write(x.tobytes())
            child.stdin.flush()
            result = child.stdout.read(len(x) * 4)
            if len(result) != len(x) * 4:
                raise RuntimeError("ONNX worker stopped early")
            return np.frombuffer(result, dtype=np.float32)

        try:
            yield score
        finally:
            child.stdin.close()
            if child.wait():
                raise RuntimeError("ONNX worker failed")


def labels(probs, n):
    if len(probs) != frame_count(n):
        raise ValueError("Unexpected frame count")
    flags = (probs >= np.float32(0.4)).astype(np.uint8).tolist()
    # Average unthresholded posteriors according to frame centre. Discard
    # labels for the final partial block, even when it contains full frames.
    blocks = n // 6400
    ticks = (200 + 160 * np.arange(len(probs))) // 6400
    sums = np.bincount(ticks, weights=probs, minlength=blocks)[:blocks]
    counts = np.bincount(ticks, minlength=blocks)[:blocks]
    return flags, (sums / counts).tolist()


def records(args):
    if args.audio:
        yield {
            "sample_id": args.sample_id or args.audio.stem,
            "audio_path": args.audio.resolve(),
        }
    else:
        with args.manifest.open(encoding="utf-8-sig") as source:
            for line in source:
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--audio", type=Path)
    inputs.add_argument("--manifest", type=Path)
    parser.add_argument("--sample-id")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--onnx-python", type=Path)
    parser.add_argument("--output", type=Path, help="Frame mask JSONL")
    parser.add_argument(
        "--onset-output",
        type=Path,
        help="Training data only. Complete-block posterior means.",
    )
    args = parser.parse_args()
    if not (args.output or args.onset_output) or (args.sample_id and args.manifest):
        parser.error("Choose at least one output. --sample-id requires --audio")
    from fireredvad.core.audio_feat import AudioFeat

    front = AudioFeat(str(args.model_dir / "cmvn.ark"))
    root = args.manifest.parent if args.manifest else Path.cwd()
    seen = set()
    created = []
    try:
        with contextlib.ExitStack() as stack:
            detect = stack.enter_context(
                detector(args.model_dir / "fireredvad_vad.onnx", args.onnx_python)
            )

            def output(path):
                if path is not None:
                    stream = stack.enter_context(path.open("x", encoding="utf8"))
                    created.append(path)
                    return stream

            masks = output(args.output)
            onset = output(args.onset_output)
            for row in records(args):
                sid = row["sample_id"]
                if not isinstance(sid, str) or not sid.strip() or sid in seen:
                    raise ValueError(f"Invalid or duplicate sample_id {sid!r}")
                seen.add(sid)
                wave = audio(row, root)
                probs = detect(features(front, wave))
                flags, speech = labels(probs, len(wave))
                if masks:
                    info = {
                        "sample_id": sid,
                        "num_samples": len(wave),
                        "pcm_sha256": hashlib.sha256(
                            wave.astype("<f4", copy=False).tobytes()
                        ).hexdigest(),
                        "flags": flags,
                    }
                    print(json.dumps(info, separators=(",", ":")), file=masks)
                if onset:
                    print(
                        json.dumps(
                            {"sample_id": sid, "speech": speech}, allow_nan=False
                        ),
                        file=onset,
                    )
            if not seen:
                raise ValueError("Empty manifest")
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    print(f"Processed {len(seen)} recording(s)")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        main()
