"""Collect prefix-only features and fit the three early-release predictors on training audio."""

import argparse
from argparse import Namespace
import json
import gzip
from pathlib import Path
import numpy as np
from inference import preview, policy


def close_gap(pending, t, first, remaining):
    """Only supervision depends on the later WRITE."""
    values = [
        (left, t - at, size, token == first, remaining) for at, left, size, token, _ in pending
    ]
    for example, (agree, reward, future) in zip(
        pending, policy.benefit_targets(values), strict=True
    ):
        yield dict(features=example[-1], agree=agree, reward=reward, future=future)


def candidates(session, wave, flags):
    from inference import probe

    history = preview.History(session.history.source)
    pending = []
    last = 0
    full = len(wave) // 6400
    if len(flags) != (len(wave) + 6399) // 6400 or not all(type(x) is bool for x in flags):
        raise ValueError(
            "Provide one boolean activity flag per block, including the last short block"
        )
    for t in range(1, len(flags) + 2):
        if t <= len(flags):
            text = session.push(wave[(t - 1) * 6400 : t * 6400], flags[t - 1])
        else:
            text = session.finish()
        if session.action == "READ":
            q = probe.query(session)
            features = history.features(q, session.read_odds, t - last)
            if last and t <= full and preview.eligible(history.source, q):
                pending.append((t, t - last, q["size"], q["joint"][0], features))
        else:
            ids = session.turns[-1].generated_ids[:-1]
            later = t <= full and any(c.isalnum() for c in probe.spelling(session, ids[1:]))
            yield from close_gap(pending, t, ids[0] if ids else None, later)
            if t <= full and any(c.isalnum() for c in text):
                last = t
            pending.clear()
            history.reset()


def collect(args):
    import torch
    from inference.translate import setup
    from inference.activity import BlockVAD

    template = setup(
        Namespace(
            size="1.7B",
            base=None,
            checkpoint=args.checkpoint,
            source=args.source,
            accelerated=False,
            bias=args.bias,
            reencode="write",
            onset=args.onset,
            trees=None,
            no_early_release=True,
        )
    )
    from simulst.data.audio import read_audio

    detector = BlockVAD(args.vad_dir) if args.vad_dir else None
    seen = set()
    with (
        args.manifest.open(encoding="utf8") as f,
        args.output.open("x", encoding="utf8") as out,
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        for line in f:
            row = json.loads(line)
            sid = row["sample_id"]
            if sid in seen or row["source_language"] != args.source:
                raise ValueError("Use one language per manifest and one row per training clip")
            seen.add(sid)
            row["audio_path"] = str(args.manifest.parent / row["audio_path"])
            wave = read_audio(row)
            if detector:
                detector.reset()
                flags = [detector.detect(wave[i : i + 6400]) for i in range(0, len(wave), 6400)]
            else:
                flags = row["active"]
            session = type(template)(
                template.model,
                template.cfg,
                source=args.source,
                bias=args.bias,
                mode="write",
                onset=template.onset,
                lexical_guard=template.preference,
                trees=None,
                early_release=False,
            )
            try:
                for example in candidates(session, wave, flags):
                    print(json.dumps(example, allow_nan=False), file=out)
            finally:
                session.close()


def export(model):
    # Store only the numeric decision trees used by inference.preview.
    trees = []
    for (tree,) in model._predictors:
        nodes = []
        for n in tree.nodes:
            if n["is_categorical"]:
                raise ValueError("Expected numeric features")
            nodes.append(
                [float(n["value"])]
                if n["is_leaf"]
                else [
                    int(n["feature_idx"]),
                    float(n["num_threshold"]),
                    int(n["left"]),
                    int(n["right"]),
                ]
            )
        trees.append(nodes)
    return [float(model._baseline_prediction.ravel()[0]), trees]


def fit(inputs, output):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    rows = []
    for path in inputs:
        with path.open(encoding="utf8") as f:
            rows.extend(json.loads(l) for l in f)
    X = np.asarray([r["features"] for r in rows], dtype=np.float64)
    if X.shape != (len(rows), 75) or not np.isfinite(X).all() or len(rows) < 120:
        raise ValueError("Use at least 120 eligible training examples with 75 finite features each")
    models = {}
    for name in ("agree", "reward", "future"):
        y = np.asarray([r[name] for r in rows], dtype=np.float64)
        if name == "agree" and set(y) != {0.0, 1.0}:
            raise ValueError("Collect both matching and nonmatching proposals")
        cls = HistGradientBoostingClassifier if name == "agree" else HistGradientBoostingRegressor
        model = cls(
            max_iter=85,
            learning_rate=0.08,
            max_leaf_nodes=10,
            min_samples_leaf=60,
            l2_regularization=2.0,
            random_state=3241,
            early_stopping=False,
            max_bins=96,
        )
        model.fit(X, y)
        models[name] = export(model)
        # Guard against a changed scikit-learn internal tree layout.
        sample = X[:128]
        expected = model.predict_proba(sample)[:, 1] if name == "agree" else model.predict(sample)
        decoded = [preview.tree_ensemble(models[name], x) for x in sample]
        if name == "agree":
            decoded = list(map(preview.sigmoid, decoded))
        np.testing.assert_allclose(decoded, expected, atol=1e-8, rtol=1e-7)
    opener = gzip.open if output.suffix == ".gz" else open
    with opener(output, "xt", encoding="utf8") as f:
        json.dump(models, f, allow_nan=False, separators=(",", ":"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_subparsers(dest="command", required=True)
    c = group.add_parser("collect", help="Run a 1.7B parent without early commitments")
    c.add_argument("manifest", type=Path)
    c.add_argument("--checkpoint", type=Path, required=True)
    c.add_argument("--source", choices=("zh", "en"), required=True)
    c.add_argument("--onset", type=Path, required=True)
    c.add_argument("--vad-dir", type=Path, help="Otherwise read 'active' booleans from each row")
    c.add_argument("--bias", type=float, default=0.0)
    c.add_argument("--output", required=True, type=Path)
    f = group.add_parser("fit", help="Fit the agreement, reward and future trees")
    f.add_argument("inputs", nargs="+", type=Path)
    f.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        collect(args)
    else:
        fit(args.inputs, args.output)


if __name__ == "__main__":
    main()
