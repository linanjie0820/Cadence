"""Short lexical lookahead at one already-observed speech prefix.
No more audio is read during the search. A branch can never select READ,
invent an extra submission, change the stop decision or change a past token.
Roll back dynamic cache extent before resolving the token. Verify equal
output with weight 0 independently of which candidates were probed.
"""

import math


def candidate(model, cache, n, prev, forbidden, depth, eid, mode):
    import torch

    bound = getattr(model.prefill, "__self__", None)
    static = hasattr(bound, "expected") and cache is bound.expected
    size = lambda: bound.actual if static else cache.get_seq_length()
    assert size() == n
    values = []
    try:
        for j in range(depth):
            response = model.prefill([prev], past_key_values=cache, cache_tokens=n + j)
            assert response.past_key_values is cache and size() == n + j + 1
            z = response.logits[0, -1].float().clone()
            z[forbidden] = -torch.inf
            norms = torch.logsumexp(z, dim=0)
            if mode == "mass":
                # Simpson concentration is small for diffuse continuations.
                v = torch.logsumexp(z * 2, dim=0) - norms * 2
            else:
                v = z.max() - norms
            values.append(float(v))
            if j + 1 < depth:
                prev = int(z.argmax())
                if prev == eid:
                    break
    finally:
        if static:
            bound.actual = n
        else:
            cache.crop(n)
    assert size() == n and values and all(math.isfinite(v) for v in values)
    return sum(values) / len(values)


def decide(s, z, spec, initial):
    import torch

    name, depth, first, gap, w, mode = spec
    if first and not initial:
        return z
    if s.cache_tokens + depth >= s.max_tokens:
        return z
    eid = s.eot_id
    forbidden = [j for j in s.forbidden_generation_token_ids if 0 <= j < len(z)]
    x = z.float().clone()
    x[forbidden] = -torch.inf
    if initial:
        x[eid] = -torch.inf
    # Between multiple adjacent hypotheses take the reference greedy top at ties.
    scores, ids = x.topk(2)
    top = x.argmax()
    if bool(top.ne(ids[0])):
        return z
    i, j = ids.tolist()
    if eid in (i, j):
        return z
    distance = float(scores[0] - scores[1])
    if distance >= gap:
        return z
    assert distance >= 0
    a, b = [
        candidate(s.model, s.past_key_values, s.cache_tokens, t, forbidden, depth, eid, mode)
        for t in (i, j)
    ]
    s.look_trials += 1
    if w * (b - a) > distance:
        s.look_changes += 1
        z = z.float().clone()
        z[j] = scores[0] + 1.0
    return z
