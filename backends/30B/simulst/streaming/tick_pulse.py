"""Open audio turn, actual 400 ms polling, close the turn only on an emission.
The text model sees the normal full ChatML delimiters on nonempty replies.
Intermediate READs retain all acoustic vectors but add no text or EOT.
"""

from .tick_vote import WRITE, READ, AUDIO_END

START = 151669
AUDIO = 151675


def delimiters(pr):
    row = pr.turn_input_ids(1)
    k = row.index(pr.audio_token_id)
    assert pr.audio_token_id == AUDIO and row[k - 1 : k + 2] == [START, AUDIO, AUDIO_END]
    return row[:k], row[k + 1 :]


def block(pr, count, opened):
    start, _ = delimiters(pr)
    # At the end a partial block may have no fresh acoustic vector.
    # Use a single boundary marker to query the model once on that clock tick.
    return ([] if opened else start) + ([AUDIO] * count if count else [START])


def close(pr, opened):
    return (
        delimiters(pr)[1] + [READ] + pr.separator_ids if opened else []
    ) + pr.source_end_input_ids


def plan(pr, writes, drop, ends, vectors, tail, due=False):
    ids = list(pr.system_ids)
    suffix = delimiters(pr)[1]
    actions = {}
    words = {}
    last = 0
    opened = False
    for k, end in enumerate(ends, 1):
        count = vectors(end) - vectors(last)
        last = end
        ids.extend(block(pr, count, opened))
        text = writes.get(k, "")
        if k in drop:
            assert not text
            if due:
                actions[len(ids)] = WRITE
        else:
            actions[len(ids)] = WRITE if text else READ
        opened = not bool(text)
        if text:
            ids.extend(suffix)
            target = pr.target_ids(text)
            words.update(enumerate(target, len(ids)))
            ids.extend(target + pr.separator_ids)
    ids.extend(close(pr, opened))
    target = pr.target_ids(tail)
    words.update(enumerate(target, len(ids)))
    ids.extend(target + pr.separator_ids)
    assert not words.keys() & actions.keys()
    labels = [-100] * len(ids)
    for pos, val in actions.items():
        assert ids[pos - 1] in (START, AUDIO)
        labels[pos] = val
    for pos, val in words.items():
        assert ids[pos - 1] not in (START, AUDIO)
        labels[pos] = val
    return ids, labels


def query(x, eot):
    # The probe sees true binary logits. The row 0 is ONLY a symbolic WRITE for
    # the policy trace, never text and never fed back to the model.
    import torch

    assert eot == READ
    z = torch.full_like(x, -torch.inf, dtype=torch.float32)
    z[0] = x[WRITE].float()
    z[READ] = x[READ].float()
    return z


def pending(turns):
    if not turns:
        return False
    t = turns[-1]
    return t.audio_embeddings is not None and not t.separator_ids


def retained(t):
    if t.separator_ids:
        return list(t.generated_ids)
    assert t.generated_ids == [READ]
    return []
