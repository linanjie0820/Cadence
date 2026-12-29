"""A native 400 ms action state with data-dependent writes.
The LLM never needs a fixed length group. An irreversible WRITE seals the
current history. Only consecutive uncommitted READs can be revisited.
"""

from . import acoustic


def crop(s, start):
    cache = s.past_key_values
    prev = s.cache_tokens
    owner = getattr(s.model.prefill, "__self__", None)
    assert len(s.protocol.system_ids) <= start <= prev
    if hasattr(owner, "expected") and cache is owner.expected:
        assert owner.actual == prev
        owner.actual = start
    else:
        assert cache.get_seq_length() == prev
        cache.crop(start)
        assert cache.get_seq_length() == start
    s.cache_tokens = start


def pending(s, maximum):
    blocks = []
    for t in reversed(s.turns):
        if len(blocks) == maximum or t.separator_ids or t.audio_embeddings is None:
            break
        assert t.generated_ids == [s.eot_id] and t.token_count == len(t.input_ids)
        blocks.append(t)
    return blocks[::-1]


def replay(s, feed, ids, audio, tape, prior, mix, seen):
    """Rewrite audio and KV of a suffix containing no public words.
    seen=True is entered only when WRITE has already been chosen.
    """
    import torch

    opens = pending(s, len(tape) - 1)
    size = 1 + len(opens)
    if size < 2 and not prior:
        return None
    spans = [len(t.audio_embeddings) for t in opens] + [len(audio)]
    assert spans == list(map(len, list(tape)[-size:]))
    if sum(spans) == 0:
        return None
    tokens = [u for t in opens for u in t.input_ids] + list(ids)
    assert tokens.count(s.protocol.audio_token_id) == sum(spans)
    saved = s.cache_tokens
    arriving = len(ids) if not seen else 0
    cut = saved + arriving - len(tokens)
    assert cut == len(s.protocol.system_ids) + sum(
        t.token_count for t in list(s.turns)[: len(s.turns) - len(opens)]
    )
    fresh, used, left = acoustic.project(s.rolling, tape, size, prior)
    raw = torch.cat([t.audio_embeddings for t in opens] + [audio])
    fresh = acoustic.mixture(raw, fresh, mix)
    parts = fresh.split(spans, dim=0)
    for p, t in zip(parts[:-1], opens, strict=True):
        t.audio_embeddings = p.detach()
    audio.copy_(parts[-1])
    crop(s, cut)
    z = feed(tokens, fresh)
    assert s.cache_tokens == saved + arriving
    s.pulse_event = [size, used, left, sum(spans), len(opens), int(seen)]
    return z


def fixed(s, feed, ids, audio, tape, prior=0, mix=1, seen=True, k=5):
    """Fixed-window control with at most five 400 ms acoustic chunks."""
    import torch

    assert seen is True and prior == 0 and mix == 1 and 2 <= k <= 20
    width = min(k, len(tape))
    assert width >= 1
    opens = pending(s, width - 1)
    size = len(opens) + 1
    assert size <= width
    spans = [len(t.audio_embeddings) for t in opens] + [len(audio)]
    assert spans == list(map(len, list(tape)[-size:]))
    count = sum(spans)

    if width < 2 or sum(map(len, list(tape)[-width:])) == 0:
        return None
    # The acoustic extent is independent of where the preceding WRITE occurred.
    full, used, history = acoustic.project(s.rolling, tape, width, 0)
    assert len(full) == sum(map(len, list(tape)[-width:])) and used in (width, width - 1)
    if count == 0:
        return None
    tokens = [u for t in opens for u in t.input_ids] + list(ids)
    assert tokens.count(s.protocol.audio_token_id) == count
    saved = s.cache_tokens
    cut = saved - len(tokens)
    assert cut == len(s.protocol.system_ids) + sum(
        t.token_count for t in list(s.turns)[: len(s.turns) - len(opens)]
    )
    raw = torch.cat([t.audio_embeddings for t in opens] + [audio])
    fresh = acoustic.mixture(raw, full[-count:], mix)
    parts = fresh.split(spans, dim=0)
    for p, t in zip(parts[:-1], opens, strict=True):
        t.audio_embeddings = p.detach()
    audio.copy_(parts[-1])
    crop(s, cut)
    z = feed(tokens, fresh)
    assert s.cache_tokens == saved
    # Native pulse_event reports the size of the rewritten KV suffix and all
    # attended acoustic blocks. The exact acoustic window is logged separately.
    s.pulse_event = [size, used, history + len(full) - count, count, len(opens), 1]
    return z
