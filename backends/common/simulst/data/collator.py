"""Complete-audio translation batches; references never enter the prompt."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .audio import read_audio
from .schema import translation_instruction


class SequenceTooLongError(ValueError):
    """Raised instead of silently discarding audio or translation tokens."""


def translation_prompt(cfg: Mapping[str, Any]) -> str:
    task = cfg["task"]
    return task["prompt_template"].format(**task)


class OfflineSTCollator:
    """Encode only the input prefix with the multimodal processor.

    Target IDs are appended after removing processor text padding, so masking
    remains exact even when audio expansion gives examples different lengths.
    Labels are unshifted; the loss function must apply the usual causal shift.
    """

    def __init__(self, processor: Any, cfg: Mapping[str, Any], training: bool = True):
        self.processor = processor
        self.cfg = cfg
        self.training = training
        self.bilingual = cfg["data"].get("source_schema") == "filtered_translation"
        self.pad_id = int(cfg["task"]["pad_token_id"])
        self.eos_id = int(cfg["task"]["train_eos_token_id"])
        self.max_tokens = int(cfg["data"]["text"]["max_sequence_tokens"])
        self.sample_rate = int(cfg["data"]["audio"]["sample_rate"])
        if self.sample_rate != 16000:
            raise ValueError("Qwen3-ASR processor requires 16 kHz audio")
        token_pad = getattr(processor.tokenizer, "pad_token_id", self.pad_id)
        if token_pad is not None and token_pad != self.pad_id:
            raise ValueError(
                f"Configured pad token {self.pad_id} differs from tokenizer {token_pad}"
            )

    def prefix(self, record=None) -> str:
        if self.bilingual:
            prompt = translation_instruction(
                self.cfg["task"], record["source_language"], record["target_language"]
            )
        else:
            prompt = translation_prompt(self.cfg)
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": [{"type": "audio", "audio": None}]},
        ]
        # The official processor supports batched chat templates. Requesting one
        # explicit batch also avoids treating the message list as text content.
        rendered = self.processor.apply_chat_template(
            [messages], tokenize=False, add_generation_prompt=True
        )
        if isinstance(rendered, (list, tuple)):
            if len(rendered) != 1:
                raise ValueError("Expected exactly one rendered translation prefix")
            rendered = rendered[0]
        if not isinstance(rendered, str) or not rendered:
            raise ValueError("Processor produced an empty translation prefix")
        return rendered

    def __call__(self, records: Sequence[Mapping[str, Any]], training: bool | None = None):
        if not records:
            raise ValueError("Cannot collate an empty batch")
        training = self.training if training is None else training
        prefixes = [self.prefix(record) for record in records]
        audios = [read_audio(record) for record in records]
        encoded = self.processor(
            text=prefixes,
            audio=audios,
            sampling_rate=self.sample_rate,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        for key in ("input_ids", "attention_mask", "input_features", "feature_attention_mask"):
            if key not in encoded:
                raise ValueError(f"Processor did not return required field: {key}")
        sequences, label_sequences = [], []
        for index, record in enumerate(records):
            mask = encoded["attention_mask"][index].bool()
            token_ids = encoded["input_ids"][index][mask].long()
            labels = torch.full_like(token_ids, -100)
            if training:
                target = record["target_text"]
                if not isinstance(target, str) or not target.strip():
                    raise ValueError(f"Empty target_text for {record.get('sample_id', index)}")
                target_ids = self.processor.tokenizer.encode(target, add_special_tokens=False)
                # A source JSONL must contain plain translations, never chat
                # delimiters. An embedded EOS would otherwise teach early stops.
                if self.eos_id in target_ids or self.pad_id in target_ids:
                    raise ValueError(
                        f"Target contains a control token: {record.get('sample_id', index)}"
                    )
                target_tensor = torch.tensor([*target_ids, self.eos_id], dtype=torch.long)
                labels = torch.cat((labels, target_tensor))
                token_ids = torch.cat((token_ids, target_tensor))
            if token_ids.numel() > self.max_tokens:
                raise SequenceTooLongError(
                    f"{record.get('sample_id', index)} expands to {token_ids.numel()} tokens "
                    f"(limit {self.max_tokens}); truncation is disabled"
                )
            sequences.append(token_ids)
            label_sequences.append(labels)
        width = max(sequence.numel() for sequence in sequences)
        input_ids = torch.full((len(records), width), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        labels = torch.full_like(input_ids, -100)
        for index, sequence in enumerate(sequences):
            offset = 0 if training else width - sequence.numel()
            stop = offset + sequence.numel()
            input_ids[index, offset:stop] = sequence
            attention_mask[index, offset:stop] = 1
            if training:
                labels[index, offset:stop] = label_sequences[index]
        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "input_features": encoded["input_features"],
            "feature_attention_mask": encoded["feature_attention_mask"],
        }
        if training:
            result["labels"] = labels
        return result
