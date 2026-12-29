"""One recording, one cache. Only uncommitted speech may be replayed."""

from dataclasses import replace

import torch
from simulst.streaming.decoder import StreamingSession
from simulst.streaming.protocol import StreamProtocol
from simulst.streaming.tick_pulse import delimiters

from . import acoustic, lookahead, preview, probe, reencoding
from .policy import Gate, admit
from .repetition import stop, trim


class CadenceSession(StreamingSession):
    """Supply one 16 kHz mono block and its activity flag at a time."""

    def __init__(
        self,
        model,
        cfg,
        *,
        source,
        bias,
        mode,
        onset,
        lexical_guard,
        trees=None,
        early_release=True,
    ):
        super().__init__(
            model, cfg, model.device, StreamProtocol(model.processor, cfg, source=source)
        )
        if mode not in {"write", "fixed", "off"}:
            raise ValueError("Choose write, fixed or off")
        if early_release and trees is None:
            raise ValueError("Early release requires the fitted prediction trees")
        self.mode = mode
        self.gate = Gate(bias)
        self.onset = onset
        self.preference = lexical_guard
        self.admitted = False
        self.activity = []
        self.emitted = False
        self.tape = acoustic.follow(self.rolling)
        self.suffix = delimiters(self.protocol)[1]
        self.trees = trees
        self.early_release = early_release
        self.history = preview.History(source)
        self.held = None
        self.last_content = 0
        self.live = None
        self.turn_input = None
        self.is_eof = False
        self.observed = None
        self.look_trials = self.look_changes = 0
        self.read_odds = None
        self.pulse_event = None
        self.action = None
        self.received = 0

    def _rebuild(self):
        live = self.live
        self.live = None
        try:
            super()._rebuild()
        finally:
            self.live = live

    def _lock(self, logits):
        if self.held is None:
            return logits
        # A previously displayed token must be reproduced in the internal history.
        out = logits.float().clone()
        out[self.held[0]] = out.max() + 64.0
        return out

    def _choose(self, logits, first):
        z = lookahead.decide(self, logits, ("write", 1, False, 1.0, 0.8, "map"), first)
        z = self.preference(self, z, first=first)
        return self._lock(z) if first else z

    def _feed(self, ids, audio_embeddings=None):
        # The decoder requests the lexical suffix only after choosing WRITE.
        if self.observed is not None and ids == self.suffix and self.live == []:
            current, self.observed = self.observed, None
            if self.mode == "write":
                reencoding.replay(self, super()._feed, *current, self.tape, 0, 1, True)
            elif self.mode == "fixed":
                reencoding.fixed(self, super()._feed, *current, self.tape)
            return self._choose(super()._feed(ids, audio_embeddings), True)
        return super()._feed(ids, audio_embeddings)

    def _advance(self, ids, audio_embeddings=None):
        z = super()._advance(ids, audio_embeddings)
        if ids is self.turn_input:
            self.live = []
            if self.is_eof:
                z = self.preference(self, z, entry=True)
                if not self.admitted:
                    z = z.float().clone()
                    z[self.eot_id] = z.max() + 48.0
                return self._lock(z)
            with torch.autocast("cuda", enabled=False):
                from .activity import pool

                if not self.admitted and len(audio_embeddings):
                    score = (
                        round(float(self.onset(pool(audio_embeddings))), 7) if self.onset else 0.0
                    )
                    self.admitted = admit(self.activity, score)
                odds = float(z[self.eot_id].float() - z[0].float()) if self.admitted else 18.0
                self.read_odds = round(odds, 6)
                write, _, _ = self.gate.step(
                    -odds, self.activity[-1] and self.admitted, self.emitted
                )
                write = write and self.admitted
                self.observed = (ids, audio_embeddings) if write else None
                z = z.clone()
                z[self.eot_id] = -torch.inf if write else torch.inf
                return z
        if self.live is not None:
            if ids == [self.eot_id]:
                self.live = None
            else:
                self.live.extend(ids)
                if self.is_eof or len(self.live) > 12:
                    z = self.preference(self, z)
                else:
                    z = self._choose(z, False)
                if stop(self.live):
                    z = z.clone()
                    z[self.eot_id] = torch.inf
        return z

    def _generate_turn(self, input_ids, audio, *args, **kwargs):
        before = self.text
        self.turn_input = input_ids
        self.is_eof = audio is None
        self.pulse_event = None
        self.observed = None
        try:
            out = super()._generate_turn(
                input_ids, None if audio is None else audio.clone(), *args, **kwargs
            )
        finally:
            self.turn_input = self.live = self.observed = None
        if out.status != "ok":
            raise RuntimeError("Unterminated turn. No partial result was committed.")
        closed = bool(self.turns[-1].separator_ids)
        self.action = "EOF" if self.is_eof else ("WRITE" if closed else "READ")
        if not closed:
            return self._preview(out)
        recent = [t.generated_ids[:-1] for t in self.turns[-3:-1]]
        body = trim(out.generated_token_ids[:-1], recent)
        if body and body != trim(body, recent):
            body = []
        if not body and self.held is not None:
            body = [self.held[0]]
        if body != out.generated_token_ids[:-1]:
            self.turns[-1].generated_ids = body + [self.eot_id]
            self.text = before + probe.spelling(self, body)
            self._rebuild()
        delta = probe.spelling(self, body)
        if any(ch.isalnum() for ch in delta):
            self.last_content = self.step_id
        self.emitted = self.emitted or bool(delta.strip())
        if self.held is not None:
            token, text = self.held
            if body[0] != token or not delta.startswith(text):
                raise RuntimeError("An early token was changed by a subsequent WRITE")
            body = body[1:]
            delta = delta[len(text) :]
            self.held = None
        self.history.reset()
        return replace(
            out,
            text_delta=delta,
            generated_token_ids=body + [self.eot_id],
            generated_token_count=len(body) + 1,
            cache_tokens_after=self.cache_tokens,
        )

    def _preview(self, out):
        if self.trees is None or self.held is not None:
            return out
        proposal = probe.query(self)
        verdict = preview.decide(
            self.trees, self.history, proposal, self.read_odds, self.step_id - self.last_content
        )
        if verdict is None or not verdict[1] or not self.last_content or not self.early_release:
            return out
        token = proposal["joint"][0]
        word = probe.spelling(self, [token])
        self.held = (token, word)
        self.action = "EARLY"
        return replace(
            out, text_delta=word, generated_token_ids=[token, self.eot_id], generated_token_count=2
        )

    @torch.no_grad()
    def push(self, pcm, voiced):
        """Append a chunk, including a possibly shorter final block, and return new text."""
        if self.received % 6400 or not 0 < len(pcm) <= 6400:
            raise ValueError("Only the last block may contain fewer than 6400 samples")
        self.activity = self.activity[-3:] + [bool(voiced)]
        start = self.received
        self.received += len(pcm)
        return self.process_chunk(pcm, start / 16000, self.received / 16000).text_delta

    @torch.no_grad()
    def finish(self):
        """Flush once, without supplying additional silence."""
        return self.finish_source().text_delta
