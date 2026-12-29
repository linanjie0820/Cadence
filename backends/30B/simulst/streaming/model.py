"""ChatML streaming with frozen audio and the offline model's vocabulary head.

Rolling-window training supplies new vectors per turn. Callers may also pass
precomputed vectors or independent acoustic chunks.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

from simulst.modeling.offline import OfflineSTModel, load_model
from .config import submission_hop
from .cadence import acoustic_block_ms, block_causal


class StreamingSTModel(nn.Module):
    accepts_loss_kwargs = True

    def __init__(self, offline: OfflineSTModel):
        super().__init__()
        self.offline = offline
        from .tick_split_head import build

        self.native_gate = build(self.base.thinker.lm_head.weight, self.cfg)
        self.native_gate.requires_grad_(offline.training)
        self.train(offline.training)

    @property
    def base(self):
        return self.offline.base

    @property
    def processor(self):
        return self.offline.processor

    @property
    def cfg(self):
        return self.offline.cfg

    @property
    def audio_dtype(self):
        return self.offline.audio_dtype

    @property
    def device(self):
        return self.base.thinker.get_input_embeddings().weight.device

    def optimizer_groups(self):
        groups = self.offline.optimizer_groups() + self.native_gate.optim()
        from .omni_lora import adapter_parameters, BACKEND

        if self.cfg["model"].get("backend") == BACKEND:
            adapters = adapter_parameters(self.offline)
            expected_count = (
                2
                * len(self.base.thinker.model.layers)
                * len(self.offline.omni_adapter["lora"]["target_modules"])
            )
            if not adapters or len(adapters) != expected_count:
                raise RuntimeError("Missing or excess LoRA projections")
            trainable = [*adapters.values(), *self.native_gate.parameters()]
            params = [p for group in groups for p in group["params"]]
            if (
                any(not p.requires_grad or p.dtype != torch.float32 for p in trainable)
                or len(params) != len(trainable)
                or set(params) != set(trainable)
                or set(trainable) != {p for p in self.parameters() if p.requires_grad}
            ):
                raise RuntimeError(
                    "Expected exactly FP32 attention adapters and the native action head"
                )
        return groups

    def parameter_report(self):
        report = self.offline.parameter_report()
        report["independent_policy_parameters"] = sum(
            p.numel() for p in self.native_gate.parameters()
        )
        report["audio_encoding_unit"] = (
            "rolling_history_new_features"
            if self.cfg["streaming"].get("history_ms")
            else "independent_streaming_chunk"
        )
        if block_causal(self.cfg):
            report["audio_encoding_unit"] = "block_causal"
            report["encoder_block_ms"] = self.cfg["streaming"].get("encoder_block_ms", 400)
        return report

    @torch.no_grad()
    def encode_features(self, input_features, feature_attention_mask):
        if input_features.ndim != 3 or feature_attention_mask.ndim != 2:
            raise ValueError("Chunk features require [chunks, mel, frames] and [chunks, frames]")
        if input_features.shape[0] != feature_attention_mask.shape[0]:
            raise ValueError("Feature and mask chunk counts differ")
        if input_features.shape[-1] != feature_attention_mask.shape[-1]:
            raise ValueError("Feature and mask frame counts differ")
        if input_features.shape[0] == 0 or (feature_attention_mask.sum(-1) <= 0).any():
            raise ValueError("Empty audio chunks are not valid encoder inputs")
        prepared = self.offline._prepare_audio(
            {
                "input_features": input_features.to(device=self.device),
                "feature_attention_mask": feature_attention_mask.to(device=self.device),
            }
        )
        # Official Qwen implementation loops over this chunk dimension, invokes
        # the frozen tower separately, and concatenates only its final vectors.
        return self.base.thinker.get_audio_features(**prepared).detach()

    def embed_inputs(self, input_ids, audio_embeddings=None):
        embeddings = self.base.thinker.get_input_embeddings()(input_ids)
        audio_token_id = int(self.base.thinker.config.audio_token_id)
        mask = input_ids.eq(audio_token_id)
        count = int(mask.sum().item())
        if isinstance(audio_embeddings, (list, tuple)):
            audio_embeddings = (
                torch.cat(list(audio_embeddings), dim=0) if audio_embeddings else None
            )
        if audio_embeddings is None:
            if count:
                raise ValueError("Audio placeholders require audio embeddings")
            return embeddings
        if audio_embeddings.ndim != 2 or audio_embeddings.shape[-1] != embeddings.shape[-1]:
            raise ValueError("Audio embeddings require [audio_vectors, text_hidden_size]")
        if count != audio_embeddings.shape[0]:
            raise ValueError(
                f"Audio placeholder/vector mismatch: {count} != {audio_embeddings.shape[0]}"
            )
        audio = audio_embeddings.detach().to(device=embeddings.device, dtype=embeddings.dtype)
        return embeddings.masked_scatter(mask.unsqueeze(-1).expand_as(embeddings), audio)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        labels=None,
        input_features=None,
        feature_attention_mask=None,
        audio_embeddings=None,
        past_key_values=None,
        cache_position=None,
        position_ids=None,
        use_cache=None,
        waves=None,
        acoustic_block_samples=None,
        num_items_in_batch=None,
        **kwargs,
    ):
        coupled = (
            self.training
            and self.cfg.get("training", {}).get("native_views")
            and labels is not None
        )
        if coupled:
            assert audio_embeddings is not None and audio_embeddings.dtype == torch.bfloat16
        if waves is not None and audio_embeddings is None and block_causal(self.cfg):
            from .block_causal import encode_recording

            stream = self.cfg["streaming"]
            block = acoustic_block_samples or 16 * acoustic_block_ms(stream, stream["submit_ms"])
            if self.cfg["runtime"].get("parallel_acoustic_batch", False):
                from .parallel_audio import encode_recordings

                if stream.get("train_cadence_start_steps") and self.training:
                    # Completed stages never reuse these graph shapes. Sealed
                    # graphs, if configured, are managed by their prewarm policy.
                    previous = getattr(self, "_training_block_samples", block)
                    lanes = getattr(self.offline, "_audio_graph_lanes", None)
                    if (
                        previous != block
                        and lanes
                        and not getattr(self.offline, "_audio_graphs_sealed", False)
                    ):
                        torch.cuda.synchronize(self.device)
                        lanes.clear()
                        with torch.cuda.device(self.device):
                            torch.cuda.empty_cache()
                    self._training_block_samples = block
                features = encode_recordings(
                    self.offline,
                    waves,
                    block,
                    max_lanes=self.cfg["runtime"].get("acoustic_max_lanes"),
                )
            else:
                features = [encode_recording(self.offline, wave, block) for wave in waves]
            audio_embeddings = torch.cat(features)
        elif waves is not None and audio_embeddings is None:
            from .acoustic import feature_stream

            hop = submission_hop(self.cfg)
            audio_embeddings = torch.cat(
                [
                    block
                    for wave in waves
                    for block in feature_stream(
                        self.offline,
                        wave,
                        self.cfg["streaming"]["window_batch"],
                        hop=hop,
                        cache_spectrogram=self.cfg["runtime"].get("cache_spectrogram", False),
                    )
                ]
            )
        if input_features is not None:
            if audio_embeddings is not None:
                raise ValueError("Supply features or cached audio embeddings, not both")
            if feature_attention_mask is None:
                raise ValueError("Independent chunk encoding requires a feature attention mask")
            audio_embeddings = self.encode_features(input_features, feature_attention_mask)
        embeddings = self.embed_inputs(input_ids, audio_embeddings)
        if position_ids is None:
            if cache_position is not None:
                positions = cache_position.view(1, -1).expand(input_ids.shape[0], -1)
            elif attention_mask is not None:
                positions = attention_mask.long().cumsum(-1) - 1
                positions.masked_fill_(attention_mask.eq(0), 1)
                positions = positions[:, -input_ids.shape[-1] :]
            else:
                positions = torch.arange(input_ids.shape[-1], device=input_ids.device).view(1, -1)
                positions = positions.expand(input_ids.shape[0], -1)
            position_ids = positions.unsqueeze(0).expand(3, -1, -1)
        # Explicit positions avoid the thinker's mutable rope_deltas state and
        # generation's prepare_inputs_for_generation branch that discards new
        # input_features whenever cache_position > 0.
        if (coupled or waves is not None) and labels is not None:
            # Apply the unchanged vocabulary head only to states with a supervised next token.
            if coupled:
                from .tick_tree_net import compute

                states = compute(
                    self.base.thinker.model, embeddings, kwargs["tree_cut"], kwargs["tree_branch"]
                )
            else:
                states = self.base.thinker.model(
                    inputs_embeds=embeddings,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                ).last_hidden_state
            y = labels[:, 1:]
            valid = y.ne(-100)
            from .tick_vote import loss as vote_loss

            tokens = y[valid]
            from .tick_pulse import START, AUDIO

            before = input_ids[:, :-1][valid]
            gate = before.eq(AUDIO) | before.eq(START)
            factor = self.cfg.get("training", {}).get("tick_vote", 1.0)
            nll = vote_loss(
                self.native_gate,
                self.base.thinker.lm_head,
                states[:, :-1][valid],
                gate,
                tokens,
                factor,
            )
            eot = tokens.eq(self.cfg["task"]["train_eos_token_id"])
            denom = num_items_in_batch if num_items_in_batch is not None else tokens.numel()
            loss = nll.sum() / denom
            return dict(
                loss=loss,
                nll=nll.detach().sum(),
                count=valid.sum(),
                eot_nll=nll.detach()[eot].sum(),
                eot_count=eot.sum(),
            )
        return self.base.thinker(
            input_ids=input_ids,
            inputs_embeds=embeddings,
            attention_mask=attention_mask,
            labels=labels,
            past_key_values=past_key_values,
            cache_position=cache_position,
            position_ids=position_ids,
            use_cache=(not self.training) if use_cache is None else use_cache,
            **kwargs,
        )

    def prefill(
        self,
        ids: Sequence[int],
        *,
        audio_embeddings=None,
        past_key_values=None,
        cache_tokens: int = 0,
    ):
        if not ids:
            raise ValueError("Cannot prefill an empty sequence")
        input_ids = torch.tensor([list(ids)], dtype=torch.long, device=self.device)
        positions = torch.arange(cache_tokens, cache_tokens + len(ids), device=self.device)
        mask = torch.ones((1, cache_tokens + len(ids)), dtype=torch.long, device=self.device)
        return self.forward(
            input_ids=input_ids,
            attention_mask=mask,
            audio_embeddings=audio_embeddings,
            past_key_values=past_key_values,
            cache_position=positions,
            use_cache=True,
        )


def load_streaming_model(cfg: Mapping[str, Any], device, for_training=True):
    """Do not alter the first-stage loader or its parameter/freezing semantics."""
    from simulst import SIZE
    from pathlib import Path
    from .omni_lora import BACKEND, MANIFEST, load_omni

    omni = (
        cfg["model"].get("backend") == BACKEND or (Path(cfg["model"]["path"]) / MANIFEST).is_file()
    )
    if omni != (SIZE == "30B"):
        raise ValueError("Use the matching backends/<size> on PYTHONPATH")
    if omni:
        return StreamingSTModel(load_omni(cfg, device, for_training))
    return StreamingSTModel(load_model(cfg, device, for_training=for_training))
