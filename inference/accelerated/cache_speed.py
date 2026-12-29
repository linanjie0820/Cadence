"""Process-local decoding optimizations for the frozen Omni Thinker.

Call install(model, kind) once per single-stream worker, before decoding.
Switch modes only between records. No original module or checkpoint is edited.

fork: keep independent DynamicLayer objects, sharing their old immutable K/V.
full: also bypass the vocabulary projection for explicit state-only updates.
none: restore the original functions. No forward is rounded or shape-bucketed.

Run directly with the same import paths as the worker for CPU checks.
"""

import copy
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from types import SimpleNamespace


def _fork_function(stats):
    import transformers

    if transformers.__version__ == "4.57.6":
        from transformers.cache_utils import DynamicCache, DynamicLayer
    else:
        DynamicCache = DynamicLayer = None

    def fork(cache):
        # 4.57.6 DynamicLayer.update uses torch.cat and rebinds its tensors.
        # Its crop() also rebinds to views. Neither writes into existing K/V.
        # Static, sliding, offloaded and unknown caches have no such guarantee.
        if (
            type(cache) is not DynamicCache
            or cache.offloading
            or not all(type(l) is DynamicLayer for l in cache.layers)
        ):
            stats["deepcopy"] += 1
            return copy.deepcopy(cache)
        out = copy.copy(cache)
        out.layers = [copy.copy(layer) for layer in cache.layers]
        stats["fork"] += 1
        return out

    return fork


_installed = []


def _replace(obj, name, value):
    _installed.append((obj, name, vars(obj).get(name), name in vars(obj)))
    setattr(obj, name, value)


def _restore():
    while _installed:
        obj, name, old, owned = _installed.pop()
        if owned:
            setattr(obj, name, old)
        else:
            delattr(obj, name)


def _skip_unused(model, peek, stats):
    from .. import reencoding as refresh
    from simulst.streaming import decoder, tick_split_head

    head = model.base.thinker.lm_head
    original_head = head.forward
    discard = ContextVar("omni_discard_projection", default=None)

    @contextmanager
    def state_only(reason):
        token = discard.set(reason)
        try:
            yield
        finally:
            discard.reset(token)

    @wraps(original_head)
    def forward(states, *args, **kwargs):
        reason = discard.get()
        if not reason:
            return original_head(states, *args, **kwargs)
        if head.training or args or kwargs or states.ndim != 3:
            raise RuntimeError("Unexpected projection call during Omni decoding")
        stats[reason] += 1
        # Module pre-hooks still see the real hidden state. Only the result's
        # shape is needed by decide(), which overwrites every vocabulary entry.
        # For a discarded replay even the last position is ignored.
        return states.new_zeros(()).expand(*states.shape[:-1], head.weight.shape[0])

    capture = tick_split_head.capture

    @contextmanager
    def capture_gate(owner):
        with capture(owner) as tap:
            if owner is model:
                with state_only("gate"):
                    yield tap
            else:
                yield tap

    rebuild = decoder.StreamingSession._rebuild

    @wraps(rebuild)
    def rebuild_cache(session):
        if session.model is not model:
            return rebuild(session)
        with state_only("rebuild"):
            return rebuild(session)

    replay = refresh.replay

    @wraps(replay)
    def revise(s, feed, ids, audio, tape, prior, mix, seen):
        # Only mode='write' uses seen=True and discards replay's logits.
        # Exit the scope *before* feeding the lexical suffix.
        if not seen or s.model is not model:
            return replay(s, feed, ids, audio, tape, prior, mix, seen)
        with state_only("revision"):
            return replay(s, feed, ids, audio, tape, prior, mix, seen)

    old_scratch = peek.scratch

    @contextmanager
    def scratch(s, back):
        with old_scratch(s, back) as original_feed:
            if not back or s.model is not model:
                yield original_feed
                return

            def feed(ids, audio=None):
                # tick_pk_peek.query discards feed(tokens, fresh) and then
                # uses the original head for suffix and next-token scores.
                if audio is not None and len(ids) == back:
                    with state_only("probe_replay"):
                        return original_feed(ids, audio)
                return original_feed(ids, audio)

            yield feed

    _replace(head, "forward", forward)
    _replace(tick_split_head, "capture", capture_gate)
    _replace(decoder.StreamingSession, "_rebuild", rebuild_cache)
    _replace(refresh, "replay", revise)
    _replace(peek, "scratch", scratch)


def install(model, kind):
    """Return live counters. This install never replaces model.prefill."""
    if kind not in ("none", "fork", "full"):
        raise ValueError(kind)
    _restore()
    stats = Counter()
    if kind == "none":
        return stats
    from .. import probe as peek

    if model.training or model.base.thinker.lm_head.training:
        raise RuntimeError("Install cache optimizations on an eval model")
    try:
        # Local binding only. Neither Python's copy module nor the cache
        # classes are patched, including for unrelated users in this worker.
        _replace(peek, "copy", SimpleNamespace(deepcopy=_fork_function(stats)))
        if kind == "full":
            _skip_unused(model, peek, stats)
    except BaseException:
        _restore()
        raise
    return stats


def check_cpu():
    """Exercise the real cache, tap and prefill branch contexts on CPU."""
    import torch
    import transformers
    from .. import probe as peek
    from simulst.streaming import tick_split_head as sh
    from transformers.cache_utils import DynamicCache

    torch.set_num_threads(1)
    torch.manual_seed(42)
    h = torch.nn.Linear(8, sh.EOT + 2, bias=False).eval()
    gate = torch.nn.Linear(8, 2, bias=False).eval()
    z = torch.randn(1, 3, 8)

    def prefill(ids, *, audio_embeddings, past_key_values, cache_tokens):
        assert cache_tokens == past_key_values.get_seq_length()
        step = torch.full((1, 2, len(ids), 4), 1.0)
        for i in range(3):
            past_key_values.update(step, -step, i)
        return SimpleNamespace(past_key_values=past_key_values, logits=h(z))

    m = SimpleNamespace(
        training=False,
        base=SimpleNamespace(thinker=SimpleNamespace(lm_head=h)),
        native_gate=gate,
        prefill=prefill,
    )
    cache = DynamicCache()
    for i in range(3):
        x = torch.randn(1, 2, 11, 4)
        cache.update(x, -x, i)
    cache.crop(9)
    s = SimpleNamespace(model=m, past_key_values=cache, cache_tokens=9)
    baseline = copy.deepcopy(cache)
    ref = h(z)
    with sh.capture(m) as tap:
        decision = sh.decide(h(z)[0, -1], m, tap.obtain(), sh.EOT)

    try:
        for kind in ("fork", "full", "none"):
            counts = install(m, kind)
            with sh.capture(m) as tap:
                got = sh.decide(h(z)[0, -1], m, tap.obtain(), sh.EOT)
            assert torch.equal(decision, got)
            for back in (0, 3):
                with peek.scratch(s, back) as feed:
                    if back:
                        feed(list(range(back)), z)
                    assert torch.equal(feed([1]), ref[0, -1])
                    assert torch.equal(feed([2]), ref[0, -1])
            try:
                with peek.scratch(s, 3) as feed:
                    feed([1, 2, 3], z)
                    raise InterruptedError
            except InterruptedError:
                pass
            assert cache.get_seq_length() == 9 and torch.equal(h(z), ref)
            for actual, expected in zip(cache.layers, baseline.layers, strict=True):
                assert torch.equal(actual.keys, expected.keys)
                assert torch.equal(actual.values, expected.values)
            if kind != "none" and transformers.__version__ == "4.57.6":
                assert counts["fork"] == 3 and not counts["deepcopy"]
            if kind == "full":
                assert counts["gate"] == 1 and counts["probe_replay"] == 2
            print("CACHE_CPU_OK", kind, dict(counts))
    finally:
        install(m, "none")


if __name__ == "__main__":
    check_cpu()
