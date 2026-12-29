"""Two hypothetical next-token distributions on a still-open speech packet.
The routine observes the prefix after its READ. It must never change the
attention cache or the decisions of the unmodified parent. No future input.
"""

import math, copy
from contextlib import contextmanager
from . import acoustic
from .reencoding import pending


@contextmanager
def scratch(s, back):
    cache = s.past_key_values
    core = getattr(s.model.prefill, "__self__", None)
    hi = s.cache_tokens
    lo = hi - back
    assert 0 < lo <= hi
    static = hasattr(core, "expected") and core.expected is cache
    if static:
        assert core.actual == hi
        saved = core.kv[:, :, :, lo:hi].clone()
        core.actual = lo
        target = cache
    else:
        assert cache.get_seq_length() == hi
        # Clone only the logical prefix. DynamicCache appends to the layers.
        # Use a separate cache even if a later probe fails or raises.
        target = copy.deepcopy(cache)
        target.crop(lo)
        assert target.get_seq_length() == lo

    def feed(ids, audio=None):
        nonlocal lo
        v = s.model.prefill(ids, audio_embeddings=audio, past_key_values=target, cache_tokens=lo)
        lo += len(ids)
        assert v.past_key_values is target
        return v.logits[0, -1].float().clone()

    try:
        yield feed
    finally:
        if static:
            if back:
                core.kv[:, :, :, hi - back : hi].copy_(saved)
            core.actual = hi
        else:
            assert cache.get_seq_length() == hi
        assert s.past_key_values is cache and s.cache_tokens == hi


def profile(s, z):
    import torch

    z[[j for j in s.forbidden_generation_token_ids if 0 <= j < len(z)]] = -torch.inf
    e = z[s.eot_id].clone()
    z[s.eot_id] = -torch.inf
    pair, ids = z.topk(2)
    # Use the first index among ties in the same way as greedy decoding.
    selected = int(z.argmax())
    total = torch.logsumexp(z, dim=0)
    p, g, c, h = torch.stack(
        [pair[0] - total, pair[0] - pair[1], e - total, torch.logsumexp(2 * z, dim=0) - 2 * total]
    ).tolist()
    assert 0 <= selected < 151644 and all(math.isfinite(v) for v in [p, g, h])
    return [selected, round(p, 6), round(g, 6), round(max(-60, min(60, c)), 6), round(h, 6)]


def spelling(s, ids):
    return s.model.processor.tokenizer.decode(
        ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )


def query(s, options="both"):
    from simulst.streaming.tick_pulse import delimiters

    allpending = pending(s, len(s.tape))
    n = len(allpending)
    if n < 2 or not s.emitted:
        return None
    suffix = delimiters(s.protocol)[1]
    if s.cache_tokens + len(suffix) + 1 >= s.max_tokens:
        return None
    raw = None
    if options == "both":
        with scratch(s, 0) as feed:
            raw = profile(s, feed(suffix))
    tokens = [k for t in allpending for k in t.input_ids]
    fresh, used, prior = acoustic.project(s.rolling, s.tape, n, 0)
    assert len(fresh) == tokens.count(s.protocol.audio_token_id)
    with scratch(s, len(tokens)) as feed:
        feed(tokens, fresh)
        joint = profile(s, feed(suffix))
        z = feed([joint[0]])
        z[[j for j in s.forbidden_generation_token_ids if 0 <= j < len(z)]] = -math.inf
        follow = int(z.argmax())
    first = spelling(s, [joint[0]])
    second = "" if follow == s.eot_id else spelling(s, [follow])
    return dict(
        age=n,
        raw=raw,
        joint=joint,
        valid=bool(any(a.isalnum() for a in first) and "\ufffd" not in first),
        alpha=bool(any(a.isalpha() for a in first)),
        size=sum(a.isalnum() for a in first),
        start=bool(first and first[0].isspace()),
        cjk=any("\u3400" <= a <= "\u9fff" for a in first),
        digit=any(a.isdigit() for a in first),
        whole=not (
            first
            and first[-1].isascii()
            and first[-1].isalpha()
            and second
            and second[0].isascii()
            and second[0].isalpha()
        ),
        end=follow == s.eot_id,
    )
