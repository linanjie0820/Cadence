"""Greedy alternative screening and MetricX-24 Hybrid reference-free scoring."""

from collections import Counter
import math
import re
import unicodedata

NEG = r"并非|禁止|未曾|未能|从未|拒绝|[不没无]|\b(?:no|not|never|nothing|nobody|none|neither|nor|cannot|without|unable|hardly)\b|n[’']t\b"


def norm(t):
    return unicodedata.normalize("NFKC", t).strip()


def compact(t):
    return re.sub(r"[\W_]+", "", t.casefold())


def digits(t):
    return re.findall(
        r"\d+(?:\.\d+)?%?", re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t.replace(" %", "%"))
    )


def names(t):
    return set(
        re.findall(
            r"(?<![a-zA-Z])(?:[A-Z]{2,}[a-zA-Z0-9]*|[a-zA-Z]+\d+[a-zA-Z0-9]*)(?![a-zA-Z])",
            t,
        )
        + re.findall(r"《([^》]{2,24})》", t)
    )


def screen(d, a, b):
    x, y = compact(a), compact(b)
    if not y or re.search(
        r"\n|\r|�|<\||^(?:原文|译文|翻译|translation|here is|sure)[ :,：]", b, re.I
    ):
        return "format"
    if x == y:
        return "unchanged"
    if not 0.70 <= len(y) / max(1, len(x)) <= 1.30:
        return "length"
    if bool(re.search("[一-鿿]", b)) != (d == "en2zh"):
        return "script"
    if sorted(digits(a)) != sorted(digits(b)):
        return "numbers"
    if bool(re.search(NEG, a, re.I)) != bool(re.search(NEG, b, re.I)):
        return "negation"
    if digits(a) != digits(b):
        return "digit_order"
    if len(re.findall(NEG, a, re.I)) != len(re.findall(NEG, b, re.I)):
        return "neg_count"
    if bool(re.search("[？?]", a)) != bool(re.search("[？?]", b)):
        return "question"
    if names(a) != names(b):
        return "entity"
    if d == "zh2en":
        for m in re.finditer(r"\b[A-Z][a-z]{2,}\b", a):
            if a[: m.start()].rstrip()[-1:] not in '.!?:"' and not re.search(
                r"\b" + m[0] + r"\b", b, re.I
            ):
                return "name"

    def count(t):
        return max(Counter(t[i : i + 9] for i in range(len(t) - 8)).values(), default=0)

    if re.search(r"(.{4,32})\1\1", y) or count(y) > max(2, count(x)):
        return "repeat"
    return ""


def load_metricx(checkpoint, tokenizer):
    import torch
    from transformers import MT5ForConditionalGeneration, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer), local_files_only=True)
    model, info = MT5ForConditionalGeneration.from_pretrained(
        str(checkpoint),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        output_loading_info=True,
    )
    if any(info.values()) or model.config.decoder_start_token_id != 0:
        raise ValueError(f"Unexpected MetricX checkpoint: {info}")
    model.eval().to("cuda")
    return model, tok


def score(pairs, model, tok):
    import torch

    tasks = []
    for j, (s, t) in enumerate(pairs):
        ids = tok.encode("source: " + s.strip() + " candidate: " + t.strip())
        assert ids[-1] == tok.eos_token_id
        if len(ids) <= 1536:
            tasks.append((j, ids[:-1]))
    tasks.sort(key=lambda z: len(z[1]))
    result = [None] * len(pairs)
    i = 0
    with torch.inference_mode():
        while i < len(tasks):
            sub = tasks[i : i + 32]
            while len(sub) * len(sub[-1][1]) > 3072:
                sub.pop()
            b = tok.pad(
                [dict(input_ids=ids) for j, ids in sub],
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            z = model(
                input_ids=b.input_ids,
                attention_mask=b.attention_mask,
                decoder_input_ids=torch.zeros(
                    (len(sub), 1), dtype=torch.long, device="cuda"
                ),
                use_cache=False,
            )
            for (j, _), x in zip(
                sub, z.logits[:, 0, 250089].float().clamp(0, 25).tolist(), strict=True
            ):
                assert math.isfinite(x)
                result[j] = x
            i += len(sub)
    return result
