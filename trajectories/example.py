"""Calculate Figure 1 from explicit prefix scores using the reference scheduler."""

import json
import numpy as np
from trajectories import ref_trajectory as ref


def fixture(ts):
    # A controlled example. Prefix log scores are inputs, not estimated from a teacher run.
    src = ["我", "昨天", "买", "的", "书，", "今天", "早上", "终于", "送", "到", "了。"]
    tgt = "The book I bought yesterday finally arrived this morning.".split()
    marks = [5, 5, 1, 3, 2, 8, 10, 6, 7]
    counts = [1, 1, 1, 1, 1, 1, 1, 1, 2]
    ss = []
    tt = []
    text = ""
    translation = ""
    a = 0
    for s, t in zip(src, ts, strict=True):
        ss.append(
            dict(
                text=s,
                start=ss[-1]["end"] if ss else 0.0,
                end=t,
                char_start=len(text),
                char_end=len(text) + len(s),
            )
        )
        text += s
    for w, nt in zip(tgt, counts, strict=True):
        piece = (" " if tt else "") + w
        tt.append(
            dict(
                text=piece,
                char_start=len(translation),
                char_end=len(translation) + len(piece),
                scored_token_indices=list(range(a, a + nt)),
            )
        )
        translation += piece
        a += nt
    sent = dict(
        source_start_char=0, source_end_char=len(text), token_start=0, token_end=a
    )
    row = dict(
        text=text,
        translation=translation,
        duration=ts[-1],
        language="Chinese",
        source_words=ss,
        target_words=tt,
        sentences=[sent],
    )
    mat = np.where(
        np.arange(len(src) + 1)[:, None] >= np.array(marks), -0.25, -7.0
    ) * np.array(counts)
    return row, mat


def construct(ts):
    row, mat = fixture(ts)
    translation = row["translation"]
    src = [w["text"] for w in row["source_words"]]
    tgt = translation.split()
    marks = (np.diff(mat, axis=0).argmax(axis=0) + 1).tolist()
    result = ref.prepare(row, mat, round(row["duration"] * 16000), "example")
    t, y, raw, packets, eof = (
        result[k] for k in ["support", "times", "raw", "grouped", "eof_text"]
    )
    assert "".join(s for k, s in packets) + eof == translation
    np.testing.assert_allclose(t[:5], [1.32] * 5)
    np.testing.assert_allclose(y[:5], [1.32, 1.32, 1.96, 1.96, 2.32])
    assert [item[0] for item in packets] == [4, 6, 10]
    return dict(
        kind="Controlled illustration",
        source=src,
        ends=ts,
        target=tgt,
        peak_indices=marks,
        peak=[ts[m - 1] for m in marks],
        readiness=list(t),
        emission=y,
        chunks=raw,
        writes=packets,
        eof=eof,
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the scored fixture as JSONL")
    args = parser.parse_args()
    ends = [0.2, 0.56, 0.88, 1.04, 1.32, 1.96, 2.32, 2.88, 3.08, 3.36, 4.0]
    print(json.dumps(construct(ends), ensure_ascii=False))
    if args.output:
        row, matrix = fixture(ends)
        row.update(
            sample_id="example",
            audio_path="example.wav",
            num_samples=64000,
            prefix_scores=matrix.tolist(),
        )
        with args.output.open("x", encoding="utf-8") as stream:
            print(json.dumps(row, ensure_ascii=False), file=stream)
