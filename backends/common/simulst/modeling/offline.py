"""Frozen audio encoder/adapter and fully trainable Qwen3 text decoder."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
import functools
import os
from typing import Any

import torch
from torch import nn


def require_flash_attention() -> str:
    try:
        import flash_attn
        from flash_attn import flash_attn_varlen_func  # noqa: F401
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "FlashAttention 2 is required for the configured audio window attention. "
            "Finish installing FlashAttention in qwen3-asr; no unmasked SDPA fallback is allowed."
        ) from exc
    return getattr(flash_attn, "__version__", "unknown")


def _dtype(name: str) -> torch.dtype:
    values = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
    if name not in values:
        raise ValueError(f"Unsupported parameter dtype: {name}")
    return values[name]


def _audio_output_lengths(lengths: torch.Tensor) -> torch.Tensor:
    # Same chunk-aware convolution length formula as the installed Qwen processor.
    rem = lengths % 100
    first = (rem - 1) // 2 + 1
    return ((first - 1) // 2 + 1 - 1) // 2 + 1 + (lengths // 100) * 13


def _decoder_layers(text_model: nn.Module) -> list[nn.Module]:
    """Official models use ModuleList; lightweight injected tests may omit it."""
    layers = getattr(text_model, "layers", None)
    return list(layers) if isinstance(layers, (nn.ModuleList, nn.Sequential, list, tuple)) else []


class OfflineSTModel(nn.Module):
    def __init__(
        self, base: nn.Module, processor: Any, cfg: Mapping[str, Any], for_training: bool = True
    ):
        super().__init__()
        self.base = base
        self.processor = processor
        self.cfg = cfg
        self.for_training = for_training
        self._audio_expected_ends: list[int] | None = None
        self._last_attention_layout: dict[str, Any] | None = None
        self._attention_layouts: list[dict[str, Any]] = []
        thinker = base.thinker
        self.audio_dtype = _dtype(cfg["runtime"]["frozen_audio_dtype"])
        master_dtype = _dtype(cfg["runtime"]["trainable_master_dtype"])
        freeze_prefixes = tuple(cfg["model"]["freeze_prefixes"])
        train_prefixes = tuple(cfg["model"]["train_prefixes"])
        for name, parameter in base.named_parameters():
            frozen = name.startswith(freeze_prefixes)
            trainable = name.startswith(train_prefixes)
            if frozen == trainable:
                raise ValueError(f"Parameter must belong to exactly one freeze/train group: {name}")
            parameter.requires_grad_(trainable and for_training)
            if parameter.is_floating_point():
                target_dtype = master_dtype if trainable and for_training else self.audio_dtype
                parameter.data = parameter.data.to(dtype=target_dtype)
        thinker.audio_tower.to(dtype=self.audio_dtype)
        thinker.audio_tower.eval()
        # All audio parameters, including proj1/proj2, are frozen. Explicit
        # no_grad also prevents retaining a graph if a caller supplies a feature
        # tensor requiring gradients accidentally.
        original_audio_forward = thinker.audio_tower.forward

        @functools.wraps(original_audio_forward)
        def frozen_audio_forward(*args, **kwargs):
            # The installed Qwen implementation invokes audio_tower once per
            # recording even for a padded batch. Validate this invocation's
            # feature_lens, rather than comparing it with whole-batch offsets.
            lengths = kwargs.get("feature_lens", args[1] if len(args) > 1 else None)
            if lengths is not None:
                self._audio_expected_ends = (
                    _audio_output_lengths(lengths.to(torch.long)).cumsum(0).detach().cpu().tolist()
                )
            with torch.no_grad():
                return original_audio_forward(*args, **kwargs)

        if cfg["model"].get("audio_no_grad", True):
            thinker.audio_tower.forward = frozen_audio_forward
        embed = thinker.model.embed_tokens.weight
        head = thinker.lm_head.weight
        if cfg["model"].get("preserve_tied_embeddings", True) and embed is not head:
            raise RuntimeError(
                "Expected shared embedding/lm_head weight; refusing to silently untie or retie it"
            )
        # Store its identity rather than assigning the Parameter to this wrapper:
        # assigning it would register a second top-level parameter/state key.
        self._shared_embedding_parameter_id = id(embed)
        checkpointing_enabled = cfg["model"].get("gradient_checkpointing_llm", True)
        checkpointing_count = cfg["model"].get("gradient_checkpointing_layer_count")
        decoder_layers = _decoder_layers(thinker.model)
        if checkpointing_count is not None:
            if isinstance(checkpointing_count, bool) or not isinstance(checkpointing_count, int):
                raise ValueError(
                    "gradient_checkpointing_layer_count must be an integer, not a boolean"
                )
            if not 0 <= checkpointing_count <= len(decoder_layers):
                raise ValueError(
                    f"gradient_checkpointing_layer_count must be between 0 and {len(decoder_layers)}"
                )
            if not checkpointing_enabled and checkpointing_count != 0:
                raise ValueError(
                    "Nonzero gradient_checkpointing_layer_count requires gradient_checkpointing_llm=True"
                )
        if for_training and checkpointing_enabled:
            thinker.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={
                    "use_reentrant": bool(cfg["model"].get("checkpoint_use_reentrant", False))
                }
            )
            # Native enable initializes each layer's checkpoint function. Layer
            # flags can then select a prefix without changing the forward code.
            # Missing count preserves the original all-layer behavior exactly.
            if checkpointing_count is not None:
                for index, layer in enumerate(decoder_layers):
                    layer.gradient_checkpointing = index < checkpointing_count
                thinker.model.gradient_checkpointing = checkpointing_count > 0
        # Enable checkpointing only in the decoder, never the frozen audio tower.
        for config in (base.config, thinker.config, thinker.model.config):
            config.use_cache = (
                bool(cfg["model"].get("train_use_cache", False)) if for_training else True
            )
        if cfg["model"]["attention"].get("require_audio_window_validation", True):
            attention = thinker.audio_tower.layers[0].self_attn
            attention.register_forward_pre_hook(self._validate_audio_attention, with_kwargs=True)
        self.train(for_training)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.thinker.audio_tower.eval()
        return self

    def _prepare_audio(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        inputs = dict(inputs)
        self._attention_layouts = []
        if inputs.get("input_features") is not None:
            inputs["input_features"] = inputs["input_features"].to(dtype=self.audio_dtype)
            mask = inputs.get("feature_attention_mask")
            if mask is None:
                raise ValueError(
                    "feature_attention_mask is required to validate audio/sample boundaries"
                )
            ends = _audio_output_lengths(mask.sum(-1).to(torch.long)).cumsum(0)
            self._audio_expected_ends = ends.detach().cpu().tolist()
        else:
            self._audio_expected_ends = None
        return inputs

    def _validate_audio_attention(self, module, args, kwargs):
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        boundaries = kwargs.get("cu_seqlens", args[1] if len(args) > 1 else None)
        if boundaries is None or hidden is None:
            raise RuntimeError("Audio attention must receive explicit cu_seqlens")
        if boundaries.ndim != 1 or boundaries.numel() < 2:
            raise RuntimeError(
                "Audio attention boundaries must be a nonempty cumulative-length vector"
            )
        points = boundaries.detach().cpu().tolist()
        if boundaries.dtype != torch.int32 or points[0] != 0 or points[-1] != hidden.shape[0]:
            raise RuntimeError(f"Invalid audio variable-length attention boundaries: {points}")
        if any(right <= left for left, right in zip(points, points[1:])):
            raise RuntimeError("Audio attention contains an empty or reversed window")
        if self._audio_expected_ends and not set(self._audio_expected_ends).issubset(points):
            raise RuntimeError("Audio attention window crosses a recording boundary")
        tower = self.base.thinker.audio_tower
        if hasattr(tower, "n_window") and hasattr(tower, "n_window_infer"):
            # Each 100-frame convolution chunk contributes at most 13 vectors;
            # the configured 800-frame attention window therefore has 104.
            convolution_width = int(_audio_output_lengths(torch.tensor(tower.n_window * 2)).item())
            max_window = convolution_width * (tower.n_window_infer // (tower.n_window * 2))
            if any(right - left > max_window for left, right in zip(points, points[1:])):
                raise RuntimeError("Audio attention exceeds the configured local window")
        self._last_attention_layout = {
            "cu_seqlens": points,
            "recording_ends": self._audio_expected_ends,
        }
        self._attention_layouts.append(self._last_attention_layout)

    def forward(self, **inputs):
        inputs = self._prepare_audio(inputs)
        inputs.setdefault("use_cache", False if self.training else True)
        # Upstream's outer Qwen3ASR class intentionally has no training forward.
        return self.base.thinker(**inputs)

    @torch.no_grad()
    def generate(self, **inputs):
        inputs = self._prepare_audio(inputs)
        inputs.pop("labels", None)
        as_dict = bool(inputs.pop("return_dict_in_generate", False))
        inputs.setdefault("use_cache", True)
        inputs.setdefault("do_sample", False)
        self.base.thinker.rope_deltas = None
        result = self.base.generate(**inputs)
        return result if as_dict or torch.is_tensor(result) else result.sequences

    def optimizer_groups(self) -> list[dict[str, Any]]:
        options = self.cfg["training"]["optimizer"]
        groups: dict[tuple[float, float], list[nn.Parameter]] = defaultdict(list)
        seen: set[int] = set()
        for name, parameter in self.base.named_parameters():
            if not parameter.requires_grad or id(parameter) in seen:
                continue
            seen.add(id(parameter))
            shared = id(parameter) == self._shared_embedding_parameter_id
            lr = float(
                options["shared_embedding_head_learning_rate"]
                if shared
                else options["learning_rate"]
            )
            exempt = (
                shared or parameter.ndim < 2 or name.endswith(".bias") or "norm" in name.lower()
            )
            decay = float(
                options["bias_norm_embedding_weight_decay"] if exempt else options["weight_decay"]
            )
            groups[(lr, decay)].append(parameter)
        if not groups:
            raise ValueError("There are no trainable parameters")
        return [
            {"params": parameters, "lr": lr, "weight_decay": decay}
            for (lr, decay), parameters in groups.items()
        ]

    def parameter_report(self) -> dict[str, Any]:
        counts = defaultdict(int, {"trainable": 0, "frozen": 0})
        dtype_counts = defaultdict(int)
        aliases = defaultdict(list)
        for name, parameter in self.base.named_parameters(remove_duplicate=False):
            aliases[id(parameter)].append(name)
        parameters = []
        for name, parameter in self.base.named_parameters():
            status = "trainable" if parameter.requires_grad else "frozen"
            counts[status] += parameter.numel()
            dtype_counts[f"{status}:{parameter.dtype}"] += parameter.numel()
            parameters.append(
                {
                    "name": name,
                    "aliases": aliases[id(parameter)],
                    "shape": list(parameter.shape),
                    "numel": parameter.numel(),
                    "dtype": str(parameter.dtype),
                    "requires_grad": parameter.requires_grad,
                    "tied_embedding_head": id(parameter) == self._shared_embedding_parameter_id,
                }
            )
        audio = self.base.thinker.audio_tower
        decoder_layers = _decoder_layers(self.base.thinker.model)
        checkpoint_indices = [
            index
            for index, layer in enumerate(decoder_layers)
            if getattr(layer, "gradient_checkpointing", False)
        ]
        return {
            **dict(counts),
            "total": sum(counts.values()),
            "dtype_parameters": dict(dtype_counts),
            "audio_trainable": sum(p.numel() for p in audio.parameters() if p.requires_grad),
            "audio_training_mode": audio.training,
            "flash_attention_deterministic": os.getenv("FLASH_ATTENTION_DETERMINISTIC", "0") == "1",
            "embedding_head_tied": self.base.thinker.model.embed_tokens.weight
            is self.base.thinker.lm_head.weight,
            "last_audio_attention_layout": self._last_attention_layout,
            "audio_attention_layouts": self._attention_layouts,
            "parameters": parameters,
            "gradient_checkpointing_layer_count": len(checkpoint_indices),
            "gradient_checkpointing_layer_indices": checkpoint_indices,
            "decoder_layer_count": len(decoder_layers),
        }


def configure_translation_generation(base: nn.Module, cfg: Mapping[str, Any]) -> None:
    """Create valid YAML-defined greedy configs without editing source files.

    The original ASR checkpoint combines do_sample=False with temperature=1e-6.
    Transformers can run that combination but refuses to save it. Both the
    outer model (serialization) and the thinker (generation) need valid configs.
    """
    from transformers import GenerationConfig

    options = cfg.get("validation", {}).get("generation", {})
    if options.get("do_sample", False) or options.get("num_beams", 1) != 1:
        raise ValueError("Offline translation uses the specified greedy generation protocol")
    for model in (base, base.thinker):
        previous = getattr(model, "generation_config", None)
        model.generation_config = GenerationConfig(
            do_sample=False,
            num_beams=1,
            use_cache=True,
            max_new_tokens=int(options.get("max_new_tokens", 512)),
            eos_token_id=list(options.get("eos_token_ids", [151645, 151643])),
            pad_token_id=int(options.get("pad_token_id", 151643)),
            bos_token_id=getattr(previous, "bos_token_id", None),
        )
        model.generation_config.validate()


def load_model(
    cfg: Mapping[str, Any], device: torch.device | str, for_training: bool = True
) -> OfflineSTModel:
    model_options = cfg["model"]
    attention = model_options["attention"]
    if attention["audio_backend"] != "flash_attention_2":
        raise ValueError(
            "Production audio backend must be flash_attention_2; window semantics cannot be dropped"
        )
    if attention["llm_backend"] != "flash_attention_2":
        raise ValueError("This configuration requires FlashAttention 2 for the text decoder")
    deterministic = cfg["runtime"].get("flash_attention_deterministic")
    if deterministic is not None:
        if not isinstance(deterministic, bool):
            raise ValueError("runtime.flash_attention_deterministic must be a boolean")
        os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1" if deterministic else "0"
    require_flash_attention()
    if torch.device(device).type != "cuda":
        raise ValueError("The production FlashAttention model must be loaded on a CUDA device")
    from qwen_asr.core.transformers_backend.modeling_qwen3_asr import (
        Qwen3ASRForConditionalGeneration,
    )
    from qwen_asr.core.transformers_backend.processing_qwen3_asr import Qwen3ASRProcessor

    processor = Qwen3ASRProcessor.from_pretrained(
        model_options["path"],
        local_files_only=model_options.get("local_files_only", True),
        fix_mistral_regex=model_options.get("fix_mistral_regex", True),
    )
    base = Qwen3ASRForConditionalGeneration.from_pretrained(
        model_options["path"],
        local_files_only=model_options.get("local_files_only", True),
        # Trainable checkpoints contain FP32 master weights. Loading them through
        # BF16 would irreversibly round them before resuming optimization.
        torch_dtype=_dtype(
            cfg["runtime"]["trainable_master_dtype"]
            if for_training
            else cfg["runtime"]["frozen_audio_dtype"]
        ),
        attn_implementation="flash_attention_2",
    )
    audio = base.thinker.audio_tower
    expected = {
        "n_window": int(attention["n_window"]),
        "n_window_infer": int(attention["n_window_infer"]),
    }
    for attribute, value in expected.items():
        if int(getattr(audio, attribute)) != value:
            raise RuntimeError(
                f"Audio {attribute} differs from validated configuration: {getattr(audio, attribute)} != {value}"
            )
    for name, config in (("audio", audio.config), ("text", base.thinker.model.config)):
        if config._attn_implementation != "flash_attention_2":
            raise RuntimeError(f"{name} attention did not activate FlashAttention 2")
    configure_translation_generation(base, cfg)
    wrapper = OfflineSTModel(base, processor, cfg, for_training=for_training)
    return wrapper.to(device=device)
