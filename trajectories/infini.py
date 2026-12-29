"""InfiniSST-style BPE alignment and multi-latency training on Cadence's 400 ms grid.

The link and release rules follow LeiLiLab/InfiniSST. The Cadence experiments
retain the same transcript, translated text and source clock across all arms.
"""

from bisect import bisect_left
from functools import lru_cache
from itertools import accumulate
from pathlib import Path
import re

import numpy as np

from trajectories.ref_trajectory import HOP, LANGUAGES, materialize


def pair_multipliers(order):
    """Draw one uniform multiplier per shuffled local pair (singleton for odd N)."""
    n = len(order)
    values = np.random.RandomState(42).randint(1, 13, size=(n + 1) // 2).repeat(2)
    plan = np.empty(n, dtype=np.uint8)
    plan[order] = values[:n]
    return plan


def schedule(count):
    import torch

    order = torch.randperm(
        count, generator=torch.Generator().manual_seed(42), device="cpu"
    ).numpy()
    return pair_multipliers(order)


def monotone_links(links, n, p):
    """Rightmost dependency, next anchor for omissions, then prefix maximum."""
    if n <= 0 or p <= 0:
        raise ValueError("Empty alignment sequence")
    right = [-1] * p
    for i, j in links:
        if not (0 <= i < n and 0 <= j < p):
            raise ValueError("Invalid SimAlign link")
        right[j] = max(i, right[j])
    right[-1] = n - 1
    for j in range(p - 2, -1, -1):
        if right[j] < 0:
            right[j] = right[j + 1]
    return list(accumulate(right, max))


def merge_chunks(base, m, n):
    """Merge blocks of m consecutive audio ticks including empty ticks."""
    if m not in range(1, 13):
        raise ValueError("Expected a chunk multiplier from 1 through 12")
    out = []
    for k, text in base:
        end = min(((k + m - 1) // m) * m, n)
        if out and out[-1][0] == end:
            out[-1][1] += text
        else:
            out.append([end, text])
    return out


def target_groups(text, language):
    if language == "zh":
        import jieba

        words = jieba.cut(text)
    else:
        words = re.findall(r"\s+|\S+", text)
    groups = []
    spaces = ""
    for word in words:
        if word.strip():
            groups.append(spaces + word)
            spaces = ""
        else:
            spaces += word
    if not groups:
        return [text]
    groups[-1] += spaces
    if "".join(groups) != text:
        raise ValueError("Segmentation changed the target text")
    return groups


def source_groups(full, language):
    if language == "zh":
        return [word.strip() for word in full], list(range(len(full)))
    text = "".join(full)
    ends = list(accumulate(map(len, full)))
    words, indices = [], []
    for match in re.finditer(r"\S+", text):
        words.append(match.group())
        indices.append(bisect_left(ends, match.end()))
    if not words:
        return [text], [len(full) - 1]
    indices[-1] = len(full) - 1
    return words, indices


def sentence_bounds(row):
    """Split only at complete source and target units in both languages."""
    src, tgt = row["source_words"], row["target_words"]
    starts = []
    for word in src:
        text = row["text"][word["char_start"] : word["char_end"]]
        starts.append(word["char_start"] + len(text) - len(text.lstrip()))
    tokens = [word["scored_token_indices"][0] for word in tgt]
    left = right = 0
    for sentence in row["sentences"][:-1]:
        x = bisect_left(starts, sentence["source_end_char"])
        y = bisect_left(tokens, sentence["token_end"])
        if left < x < len(src) and right < y < len(tgt):
            yield x, y
            left, right = x, y
    yield len(src), len(tgt)


class Aligner:
    def __init__(self, model, device):
        from simalign import SentenceAligner

        path = Path(model).resolve(strict=True)
        self.model = SentenceAligner(
            model=str(path),
            token_type="bpe",
            matching_methods="a",
            device=device,
            layer=8,
        )
        self.tok = self.model.embed_loader.tokenizer
        config = self.model.embed_loader.emb_model.config
        self.limit = (
            min(int(self.tok.model_max_length), int(config.max_position_embeddings)) - 2
        )
        if self.model.matching_methods != ["inter"] or self.limit != 510:
            raise ValueError(
                "Expected SimAlign intersection links and LaBSE's 510-token budget"
            )

    @lru_cache(maxsize=120000)
    def token_info(self, word):
        tokens = self.tok.tokenize(word)
        return (word, len(tokens)) if tokens else (self.tok.unk_token, 1)

    def segment(self, src, tgt):
        x = [self.token_info(w) for w in src]
        y = [self.token_info(w) for w in tgt]
        if max(sum(n for _, n in z) for z in (x, y)) > self.limit:
            if min(len(x), len(y)) < 2:
                raise ValueError("Cannot subdivide an overlength alignment pair")
            a, c = len(x) // 2, len(y) // 2
            return self.segment(src[:a], tgt[:c]) + [
                a + i for i in self.segment(src[a:], tgt[c:])
            ]
        links = self.model.get_word_aligns([w for w, _ in x], [w for w, _ in y])[
            "inter"
        ]
        if not links:
            raise ValueError("SimAlign found no intersection links")
        return monotone_links(links, len(x), len(y))


def labels(row, samples, aligner, multiplier):
    src, tgt = row["source_words"], row["target_words"]
    source, target = LANGUAGES[row["language"]]
    # Include any whitespace missing between externally supplied word spans.
    ends = [0] + [w["char_end"] for w in src]
    full = [row["text"][a:b] for a, b in zip(ends, ends[1:])]
    first = second = 0
    pieces, times = [], []
    for a, c in sentence_bounds(row):
        words, ix = source_groups(full[first:a], source)
        sub = target_groups("".join(w["text"] for w in tgt[second:c]), target)
        anchors = aligner.segment(words, [s.strip() for s in sub])
        if len(anchors) != len(sub) or ix[anchors[-1]] != len(full[first:a]) - 1:
            raise ValueError("Missing final alignment anchor")
        pieces.extend(sub)
        times.extend(src[first + ix[i]]["end"] for i in anchors)
        first, second = a, c
    ref = dict(row, target_words=[dict(text=s) for s in pieces])
    base, eof = materialize(ref, samples, times, len(times))
    ticks = (samples + HOP - 1) // HOP
    return merge_chunks(base, multiplier, ticks), eof
