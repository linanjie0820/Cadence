"""A recording is one session; only its retained model context is bounded.

No reference text/steps are accepted here.  Completion of an assistant turn is
not completion of the stream. An optional final text-only turn signals source EOF.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import time
from typing import Any

import torch

from .cadence import acoustic_block_ms, block_causal
from .config import history_limits, submission_hop
from .protocol import StreamProtocol
from . import tick_pulse as pulse


@dataclass
class RetainedTurn:
    source_start: float
    source_end: float
    input_ids: list[int]
    audio_embeddings: torch.Tensor | None
    generated_ids: list[int]
    separator_ids: list[int]

    @property
    def token_count(self):
        return len(self.input_ids) + len(pulse.retained(self)) + len(self.separator_ids)


@dataclass
class TurnResult:
    step_id: int
    source_start: float
    source_end: float
    text_delta: str
    generated_token_ids: list[int]
    generated_token_count: int
    status: str
    stop_reason: str
    first_token_wall: float | None
    commit_wall: float
    compute_seconds: float
    feature_seconds: float
    encode_seconds: float
    prefill_seconds: float
    rebuild_seconds: float
    decode_seconds: float
    cache_tokens_before: int
    cache_tokens_after: int
    active_turns: int
    active_audio_vectors: int
    token_events: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


class StreamingSession:
    def __init__(self, model, cfg, device=None, protocol=None):
        self.model = model
        self.cfg = cfg
        self.device = torch.device(device) if device is not None else model.device
        self.protocol = protocol if protocol is not None else StreamProtocol(model.processor, cfg)
        options = cfg.get("streaming", {})
        generation = {
            **cfg.get("validation", {}).get("generation", {}),
            **options.get("generation", {}),
        }
        self.max_new_tokens = int(
            options.get("max_new_tokens_per_turn", generation.get("max_new_tokens", 128))
        )
        self.wait_bias = float(
            options.get("wait_bias", generation.get("wait_bias", generation.get("eot_bias", 0.0)))
        )
        self.wait_bias_scope = options.get("wait_bias_scope", "all_tokens")
        if self.wait_bias_scope not in ("all_tokens", "first_token"):
            raise ValueError("wait_bias_scope must be all_tokens or first_token")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens_per_turn must be positive")
        self.eot_id = int(self.protocol.eot_id)
        self.forbidden_generation_token_ids = tuple(
            token_id
            for token_id in getattr(self.protocol, "forbidden_generation_token_ids", ())
            if token_id != self.eot_id
        )
        if int(options.get("eot_token_id", self.eot_id)) != self.eot_id:
            raise ValueError("Configured turn EOT does not match the protocol")
        data_options = cfg.get("data", {})
        self.sample_rate = int(
            data_options.get("audio", {}).get("sample_rate", data_options.get("sample_rate", 16000))
        )
        history = options.get("history", cfg.get("history", {}))
        window, step, self.max_tokens = history_limits(history)
        self.window_samples = round(window * self.sample_rate)
        self.evict_samples = round(step * self.sample_rate)
        if self.evict_samples < 1:
            raise ValueError("History eviction interval is shorter than one sample")
        self.past_key_values = None
        self.cache_tokens = 0
        self.turns: list[RetainedTurn] = []
        self.step_id = 0
        self.failed = False
        self.finished = False
        self.text = ""
        self.last_source_end: float | None = None
        self.rolling = None
        if options.get("history_ms") is not None:
            from .acoustic import RollingAudio
            from .block_causal import CachedAudio

            hop = submission_hop(cfg)
            if block_causal(cfg):
                block = 16 * acoustic_block_ms(options, options["submit_ms"])
                self.rolling = CachedAudio(model.offline, hop=hop, block=block)
            else:
                self.rolling = RollingAudio(model.offline, hop=hop)
        self.started_wall = time.perf_counter()
        self.model.eval()

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _clock(self):
        self._sync()
        return time.perf_counter()

    def _advance(self, ids, audio_embeddings=None):
        if ids is not getattr(self, "pulse_query", None):
            return self._feed(ids, audio_embeddings)
        from .tick_split_head import capture, decide

        with capture(self.model) as tap:
            z = self._feed(ids, audio_embeddings)
            return decide(z, self.model, tap.obtain(), self.eot_id)

    def _feed(self, ids, audio_embeddings=None):
        output = self.model.prefill(
            ids,
            audio_embeddings=audio_embeddings,
            past_key_values=self.past_key_values,
            cache_tokens=self.cache_tokens,
        )
        if getattr(output, "past_key_values", None) is None:
            raise RuntimeError("Incremental decoding requires an updated KV cache")
        self.past_key_values = output.past_key_values
        self.cache_tokens += len(ids)
        return output.logits[0, -1]

    def _rebuild(self):
        self.past_key_values = None
        self.cache_tokens = 0
        ids = list(self.protocol.system_ids)
        audio = []
        if self.turns and self.turns[0].input_ids[0] in (pulse.AUDIO, pulse.START):
            # Reopen the left edge of a retained run after history eviction.
            self.turns[0].input_ids = pulse.delimiters(self.protocol)[0] + self.turns[0].input_ids
        for turn in self.turns:
            ids.extend(turn.input_ids)
            ids.extend(pulse.retained(turn))
            ids.extend(turn.separator_ids)
            if turn.audio_embeddings is not None:
                audio.append(turn.audio_embeddings)
        embeddings = torch.cat(audio, dim=0) if audio else None
        self._feed(ids, embeddings)
        assert self.cache_tokens == len(self.protocol.system_ids) + sum(
            t.token_count for t in self.turns
        )

    def _make_room(self, input_tokens, source_end):
        # Reserve the entire allowed output plus separator *before* a turn;
        # a turn and an unfinished generation are never split by eviction.
        reserve = input_tokens + self.max_new_tokens + len(self.protocol.separator_ids)
        if len(self.protocol.system_ids) + reserve > self.max_tokens:
            raise ValueError("System/current-turn/generation reserve exceeds the position budget")

        end = round(source_end * self.sample_rate)
        count = 0
        while count < len(self.turns):
            oldest = round(self.turns[count].source_start * self.sample_rate)
            if end - oldest <= self.window_samples:
                break
            # Round up to the first complete turn ending at or beyond this cutoff.
            cutoff = oldest + self.evict_samples
            while count < len(self.turns):
                turn = self.turns[count]
                count += 1
                if round(turn.source_end * self.sample_rate) >= cutoff:
                    break

        time_limited = count > 0
        token_deficit = self.cache_tokens + reserve - self.max_tokens
        if not time_limited and token_deficit <= 0:
            return []
        freed = sum(turn.token_count for turn in self.turns[:count])
        while freed < token_deficit:
            freed += self.turns[count].token_count
            count += 1

        first, last = self.turns[0], self.turns[count - 1]
        del self.turns[:count]
        self._rebuild()
        return [
            {
                "event_type": "context_eviction",
                "source_start": first.source_start,
                "source_end": last.source_end,
                "turns": count,
                "at_source_end": source_end,
                "time_limit": time_limited,
                "position_limit": token_deficit > 0,
            }
        ]

    @torch.no_grad()
    def process_chunk(self, wave, source_start: float, source_end: float):
        from .data import extract_chunk_features

        if self.finished:
            raise RuntimeError("The source-end turn has already been submitted")
        if self.failed:
            raise RuntimeError(
                "This session has an unterminated turn; do not continue it as a normal stream"
            )
        if not source_end > source_start >= 0:
            raise ValueError("An audio chunk needs a positive, nonnegative source interval")
        if (
            self.last_source_end is not None
            and abs(source_start - self.last_source_end) > 1 / self.sample_rate + 1e-6
        ):
            raise ValueError("A session must receive contiguous, chronological audio chunks")
        if getattr(wave, "ndim", 1) != 1 or len(wave) == 0:
            raise ValueError("A chunk must contain nonempty mono waveform samples")
        expected = (source_end - source_start) * self.sample_rate
        if abs(len(wave) - expected) > 1.01:
            raise ValueError("Waveform length disagrees with the source interval")
        interval_samples = round(source_end * self.sample_rate) - round(
            source_start * self.sample_rate
        )
        if interval_samples > self.window_samples:
            raise ValueError("A single audio turn exceeds the LLM history window")
        started = self._clock()
        if self.rolling is not None:
            feature_done = started
            audio = self.rolling.push(wave)
            encode_done = self._clock()
        else:
            feature = extract_chunk_features(self.model.processor, wave, self.sample_rate)
            feature_done = self._clock()
            audio = self.model.encode_features(
                feature["input_features"], feature["feature_attention_mask"]
            )
            encode_done = self._clock()
            if int(feature["audio_vector_count"]) != audio.shape[0]:
                raise RuntimeError("Processor audio vector count differs from encoder output")
        input_ids = pulse.block(self.protocol, audio.shape[0], pulse.pending(self.turns))
        return self._generate_turn(
            input_ids, audio, source_start, source_end, started, feature_done, encode_done
        )

    @torch.no_grad()
    def finish_source(self):
        """The source is exhausted. Generate one final answer without any new audio."""
        if not self.cfg["streaming"].get("source_end_turn", False):
            raise ValueError("This model does not use a source-end turn")
        if self.last_source_end is None or self.failed or self.finished:
            raise RuntimeError("A source-end turn requires a live, complete audio session")
        self.finished = True
        end = self.last_source_end
        started = self._clock()
        return self._generate_turn(
            pulse.close(self.protocol, pulse.pending(self.turns)),
            None,
            end,
            end,
            started,
            started,
            started,
        )

    def _generate_turn(
        self, input_ids, audio, source_start, source_end, started, feature_done, encode_done
    ):
        before = self.cache_tokens
        if self.past_key_values is None:
            self._advance(self.protocol.system_ids)
        prolog, suffix = pulse.delimiters(self.protocol)
        events = self._make_room(len(input_ids) + len(prolog) + len(suffix), source_end)
        rebuild_done = self._clock()
        # Initial system prefill is counted here as setup/rebuild time; later
        # normal turns perform no system or retained-history recomputation.
        self.pulse_query = input_ids if audio is not None else None
        logits = self._advance(input_ids, audio)
        self.pulse_query = None
        opened = False
        if audio is not None:
            # The regular -2 first-token bias is centered to 0 (binary decision).
            opened = bool((logits[self.eot_id] - logits[0] + self.wait_bias + 2 >= 0).item())
            if not opened:
                input_ids = input_ids + suffix
                logits = self._feed(suffix)
                logits = logits.clone()
                logits[self.eot_id] = -torch.inf  # first token conditional on WRITE
        prefill_done = self._clock()
        generated = []
        token_events = []
        first_token_wall = None
        completed = False
        forbidden_ids = [
            token_id
            for token_id in self.forbidden_generation_token_ids
            if 0 <= token_id < logits.shape[-1]
        ]
        if opened:
            generated = [self.eot_id]
            token_events = [
                dict(
                    token_id=self.eot_id,
                    source_end=source_end,
                    emission_wall=self._clock() - self.started_wall,
                )
            ]
            completed = True
        for _ in range(0 if opened else self.max_new_tokens):
            # A turn-initial EOT waits for audio. A later EOT completes the reply.
            bias = self.wait_bias if not generated or self.wait_bias_scope == "all_tokens" else 0.0
            if bias or forbidden_ids:
                logits = logits.clone()
                if bias:
                    logits[self.eot_id] += bias
                if forbidden_ids:
                    logits[forbidden_ids] = -torch.inf
            token = int(torch.argmax(logits).item())
            generated.append(token)
            emitted = self._clock() - self.started_wall
            token_events.append(
                {"token_id": token, "source_end": source_end, "emission_wall": emitted}
            )
            if token != self.eot_id and first_token_wall is None:
                first_token_wall = emitted
            # Consume every predicted token, including im_end. Otherwise the
            # next turn would silently omit the prior turn's final token.
            logits = self._advance([token])
            if token == self.eot_id:
                completed = True
                break
        separator = list(self.protocol.separator_ids) if completed and not opened else []
        if separator:
            self._advance(separator)
        ended = self._clock()
        body = generated[:-1] if completed else generated
        delta = self.model.processor.tokenizer.decode(
            body,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        self.turns.append(
            RetainedTurn(
                source_start,
                source_end,
                input_ids,
                audio.detach() if audio is not None else None,
                generated,
                separator,
            )
        )
        if completed:
            assert self.cache_tokens == len(self.protocol.system_ids) + sum(
                t.token_count for t in self.turns
            )
        self.text += delta
        self.last_source_end = source_end
        self.failed = not completed
        result = TurnResult(
            step_id=self.step_id,
            source_start=source_start,
            source_end=source_end,
            text_delta=delta,
            generated_token_ids=generated,
            generated_token_count=len(generated),
            status="ok" if completed else "unterminated",
            stop_reason="eot" if completed else "max_new_tokens",
            first_token_wall=first_token_wall,
            commit_wall=ended - self.started_wall,
            compute_seconds=ended - started,
            feature_seconds=feature_done - started,
            encode_seconds=encode_done - feature_done,
            prefill_seconds=prefill_done - rebuild_done,
            rebuild_seconds=rebuild_done - encode_done,
            decode_seconds=ended - prefill_done,
            cache_tokens_before=before,
            cache_tokens_after=self.cache_tokens,
            active_turns=len(self.turns),
            active_audio_vectors=sum(
                turn.audio_embeddings.shape[0]
                for turn in self.turns
                if turn.audio_embeddings is not None
            ),
            token_events=token_events,
            events=events,
        )
        self.step_id += 1
        return result

    def close(self):
        self.past_key_values = None
        self.cache_tokens = 0
        self.turns.clear()
