"""Cadence Hy-MT2 teacher. Score every source prefix against immutable target IDs."""

import numpy as np


TEMPLATES = {
    "en2zh": "将以下文本翻译为简体中文，注意只需要输出翻译后的结果，不要额外解释：\n\n{source_text}",
    "zh2en": "将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n\n{source_text}",
}
OPTIONS = dict(
    dtype="bfloat16",
    tensor_parallel_size=1,
    max_model_len=8192,
    max_num_seqs=64,
    max_num_batched_tokens=8192,
    gpu_memory_utilization=0.90,
    enable_prefix_caching=False,
    async_scheduling=False,
    generation_config="vllm",
)
GENERATE = dict(
    temperature=0.7, top_p=1.0, top_k=-1, repetition_penalty=1.0, max_tokens=4096
)
SCORE_REQUEST_TOKEN_BUDGET = 16384


class Reject(ValueError):
    """A known sample issue."""


def rendered(tok, direction, source):
    message = TEMPLATES[direction].format(source_text=source)
    text = tok.apply_chat_template(
        [{"role": "user", "content": message}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tok.encode(text, add_special_tokens=False)


def score_batches(tok, direction, text, ends, ids):
    batch, total = [], 0
    for end in ends:
        prompt = rendered(tok, direction, text[:end]) + ids
        if len(prompt) + 1 > OPTIONS["max_model_len"]:
            raise Reject("full_reference_exceeds_context")
        if batch and (
            len(batch) >= OPTIONS["max_num_seqs"]
            or total + len(prompt) > SCORE_REQUEST_TOKEN_BUDGET
        ):
            yield batch
            batch, total = [], 0
        batch.append(prompt)
        total += len(prompt)
    if batch:
        yield batch


def score(engine, tok, row, direction, params):
    words, units, ids = row["source_words"], row["target_words"], row["target_ids"]
    matrix = np.empty((len(words) + 1, len(units)), dtype="<f4")
    ends = [0] + [w["char_end"] for w in words]
    a = 0
    for prompts in score_batches(tok, direction, row["text"], ends, ids):
        replies = engine.generate(
            [{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False
        )
        for offset, (p, reply) in enumerate(zip(prompts, replies, strict=True)):
            lp = reply.prompt_logprobs
            if (
                list(reply.prompt_token_ids) != p
                or lp is None
                or len(lp) != len(p)
                or list(lp.token_ids[-len(ids) :]) != ids
            ):
                raise RuntimeError("Reference and scored positions differ")
            native = np.asarray(lp.logprobs[-len(ids) :], dtype=np.float64)
            matrix[a + offset] = [
                native[w["scored_token_indices"]].sum() for w in units
            ]
        a += len(prompts)
    if a != len(ends):
        raise RuntimeError("Incomplete prefix coverage")
    if not np.isfinite(matrix).all():
        raise RuntimeError("Nonfinite word probability")
    gains = np.diff(matrix.astype(np.float64), axis=0)
    peaks = gains.argmax(axis=0)
    targets = [
        dict(
            w,
            raw_peak_s=words[int(p)]["end"],
            peak_source_index=int(p) + 1,
            peak_log_gain=float(gains[p, j]),
        )
        for j, (w, p) in enumerate(zip(units, peaks))
    ]
    return dict(row, target_words=targets), matrix
