"""Reuse an already evaluated lexical candidate, at most on the next live feed.

Install once outside guarded_call, on one frozen eval model per process.
The reference lookahead still scores both candidates and rolls them back.
Keep a reference to each returned K/V *before* that rollback, then reinstate
only the actually submitted token. Do not predict which token later lexical
guards or an irrevocable prefix will select.

No model.prefill monkeypatch. Probe/scratch prefill never visits the session's
_feed method and thus cannot consume a live candidate. No GPU comparisons or
data transfers are added. Run this module directly for isolated CPU tests.
"""

from collections import Counter
from contextvars import ContextVar
import copy
from functools import wraps
from types import SimpleNamespace

import torch


_saved = []
_slot = "_omni_lexical_trial"


def _patch(obj, name, replacement):
    _saved.append((obj, name, getattr(obj, name)))
    setattr(obj, name, replacement)


def _mode():
    return (
        torch.is_grad_enabled(),
        torch.is_inference_mode_enabled(),
        torch.is_autocast_enabled("cuda"),
        torch.get_autocast_dtype("cuda"),
        torch.is_autocast_enabled("cpu"),
        torch.get_autocast_dtype("cpu"),
    )


def _refs(cache):
    # DynamicLayer.crop rebinds the attributes. Each pre-crop tensor here
    # continues to own the original, unrounded n+1 positions after the crop.
    return tuple((l, l.keys, l.values, l.keys._version, l.values._version) for l in cache.layers)


def _unchanged(cache, refs, current):
    if len(cache.layers) != len(refs):
        return False
    for layer, (owner, k, v, kver, vver) in zip(cache.layers, refs):
        if layer is not owner or k._version != kver or v._version != vver:
            return False
        if current and (layer.keys is not k or layer.values is not v):
            return False
    return True


def install(model, enabled: bool):
    """Enable/disable between independent recordings. Return live counters."""
    while _saved:
        obj, name, old = _saved.pop()
        setattr(obj, name, old)
    stats = Counter()
    if not enabled:
        return stats
    import transformers
    from .. import lookahead as look
    from simulst.streaming import decoder

    if transformers.__version__ != "4.57.6":
        stats["unsupported_version"] += 1
        return stats
    from transformers.cache_utils import DynamicCache, DynamicLayer

    if model.training:
        raise RuntimeError("Expected frozen Omni eval model")
    # A frozen model does not change during the two trials and the immediate
    # next feed. The guard also detects regular in-place weight updates.
    weights = tuple((p, p._version) for p in model.parameters() if not p.is_inference())
    bound = model.prefill
    driver = getattr(bound, "__self__", None)
    if driver is not model or any(p.is_inference() for p in model.parameters()):
        stats["unsupported_driver"] += 1
        return stats
    candidate, decide = look.candidate, look.decide
    original_feed = decoder.StreamingSession._feed
    trial = ContextVar("current_lexical_trial", default=None)
    install_id = object()

    @wraps(candidate)
    def score(model, cache, n, prev, forbidden, depth, eid, mode):
        active = trial.get()
        if (
            active is None
            or active.cache is not cache
            or active.n != n
            or active.session.model is not model
            or depth != 1
        ):
            return candidate(model, cache, n, prev, forbidden, depth, eid, mode)

        def record(ids, *, past_key_values, cache_tokens):
            if (
                past_key_values is not cache
                or cache_tokens != n
                or ids != [prev]
                or _mode() != active.mode
                or cache.get_seq_length() != n
            ):
                raise RuntimeError("Lookahead changed its one-token prefill contract")
            out = bound(ids, past_key_values=cache, cache_tokens=n)
            if (
                out.past_key_values is not cache
                or cache.get_seq_length() != n + 1
                or out.logits.shape[:2] != (1, 1)
            ):
                raise RuntimeError("Unexpected one-token output")
            active.options[prev] = (_refs(cache), out.logits[0, -1].clone())
            stats["candidates"] += 1
            return out

        # A per-call facade leaves real prefill (also used by scratch) intact.
        return candidate(
            SimpleNamespace(prefill=record), cache, n, prev, forbidden, depth, eid, mode
        )

    @wraps(decide)
    def choose(s, z, spec, initial):
        cache = s.past_key_values
        s.__dict__.pop(_slot, None)
        if (
            s.model is not model
            or model.training
            or spec[1] != 1
            or torch.is_grad_enabled()
            or torch.is_inference_mode_enabled()
            or type(cache) is not DynamicCache
            or cache.offloading
            or model.prefill != bound
            or not cache.layers
            or any(
                type(l) is not DynamicLayer
                or not l.is_initialized
                or l.keys.is_inference()
                or l.values.is_inference()
                for l in cache.layers
            )
        ):
            return decide(s, z, spec, initial)
        active = SimpleNamespace(
            owner=install_id, session=s, cache=cache, n=s.cache_tokens, mode=_mode(), options={}
        )
        token = trial.set(active)
        try:
            result = decide(s, z, spec, initial)
        finally:
            trial.reset(token)
        if len(active.options) == 2:
            assert cache.get_seq_length() == active.n
            active.prefix = _refs(cache)
            del active.session
            setattr(s, _slot, active)
            stats["trials"] += 1
        return result

    @wraps(original_feed)
    def feed(self, ids, audio_embeddings=None):
        active = self.__dict__.pop(_slot, None)
        if active is not None:
            cache = self.past_key_values
            opt = (
                active.options.get(ids[0])
                if audio_embeddings is None and len(ids) == 1 and type(ids[0]) is int
                else None
            )
            if (
                opt is not None
                and active.owner is install_id
                and self.model is model
                and not model.training
                and model.prefill == bound
                and cache is active.cache
                and not cache.offloading
                and self.cache_tokens == active.n == cache.get_seq_length()
                and _mode() == active.mode
                and _unchanged(cache, active.prefix, True)
                and _unchanged(cache, opt[0], False)
                and all(p._version == version for p, version in weights)
            ):
                for layer, k, v, _, _ in opt[0]:
                    layer.keys, layer.values = k, v
                self.cache_tokens += 1
                assert self.cache_tokens == cache.get_seq_length()
                stats["hits"] += 1
                return opt[1]
            stats["misses"] += 1
        return original_feed(self, ids, audio_embeddings)

    _patch(look, "candidate", score)
    _patch(look, "decide", choose)
    _patch(decoder.StreamingSession, "_feed", feed)
    return stats


@torch.no_grad()
def check_cpu():
    from .. import lookahead as look
    from .. import probe as peek
    from simulst.streaming import decoder
    from transformers.cache_utils import DynamicCache

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1), requires_grad=False)
            self.calls = 0

        def prefill(self, ids, *, audio_embeddings=None, past_key_values, cache_tokens):
            assert past_key_values.get_seq_length() == cache_tokens
            self.calls += 1
            step = torch.full((1, 2, len(ids), 4), float(ids[0])) * self.weight
            for i in range(3):
                past_key_values.update(step + i, step - i, i)
            logits = (torch.arange(7).reshape(1, 1, -1) * (1.0 + ids[0])) * self.weight
            return SimpleNamespace(past_key_values=past_key_values, logits=logits)

    torch.set_num_threads(1)
    model = Model().eval()
    initial_cache = DynamicCache()
    model.prefill([0, 0, 0], past_key_values=initial_cache, cache_tokens=0)

    def run(enabled, case):
        stats = install(model, enabled)
        cache = copy.deepcopy(initial_cache)
        s = SimpleNamespace(
            model=model,
            cache_tokens=3,
            past_key_values=cache,
            eot_id=6,
            max_tokens=50,
            forbidden_generation_token_ids=[],
            look_trials=0,
            look_changes=0,
        )
        logits = torch.tensor([0.0, 6.0, 5.9, 0.0, 0.0, 0.0, -1.0])
        choice = look.decide(s, logits, ("unit", 1, False, 1.0, 0.8, "map"), True)
        assert s.look_trials == 1
        ids = [2 if case == "second" else (3 if case == "unknown" else 1)]
        if case == "scratch":
            with peek.scratch(s, 0) as scratch:
                scratch([1])
            assert cache.get_seq_length() == 3 and not stats["hits"]
        if case == "mutated":
            cache.layers[1].keys.add_(3.0)
        if case == "rebound":
            cache.layers[2].values = cache.layers[2].values.clone()
        if case == "weight":
            model.weight.add_(1.0)
        before = model.calls
        got = decoder.StreamingSession._feed(s, ids, None)
        if case == "weight":
            model.weight.sub_(1.0)
        assert cache.get_seq_length() == s.cache_tokens == 4
        hit = enabled and case in ("first", "second", "scratch")
        assert model.calls - before == int(not hit) and stats["hits"] == int(hit), (case, stats)
        return [choice, got, *(v for l in cache.layers for v in (l.keys, l.values))]

    try:
        for case in ("first", "second", "unknown", "scratch", "mutated", "rebound", "weight"):
            base = run(False, case)
            fast = run(True, case)
            assert all(torch.equal(a, b) for a, b in zip(base, fast, strict=True))
            print("LOOK_CPU_OK", case)
    finally:
        install(model, False)


if __name__ == "__main__":
    check_cpu()
