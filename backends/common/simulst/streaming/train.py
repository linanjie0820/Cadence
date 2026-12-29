"""Train Cadence or its optional complete-audio translation initializer."""

import argparse
import hashlib
from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
from safetensors.torch import load_file, save_file

from simulst import SIZE
from simulst.config import load_config
from simulst.data.collator import OfflineSTCollator
from simulst.data.dataset import IndexedDataset
from simulst.modeling.offline import load_model
from simulst.training.loss import token_loss_sums
from .artifacts import fingerprint, verify
from .chatml_batch import ChatMLCollator
from .model import load_streaming_model
from .omni_lora import BACKEND, save_adapter
from .protocol import StreamProtocol


class OfflineObjective(torch.nn.Module):
    """Use the same global target-token denominator as the streaming trainer."""

    accepts_loss_kwargs = True

    def __init__(self, offline):
        super().__init__()
        self.offline = offline

    def forward(self, labels, num_items_in_batch=None, **inputs):
        logits = self.offline(**inputs).logits
        totals = token_loss_sums(logits, labels, self.offline.cfg["task"]["train_eos_token_id"])
        denom = num_items_in_batch if num_items_in_batch is not None else totals.token_count
        return {"loss": totals.nll_sum / denom}

    def optimizer_groups(self):
        return self.offline.optimizer_groups()


def resume_files(world):
    rng = [f"rng_state_{i}.pth" for i in range(world)] if world > 1 else ["rng_state.pth"]
    return ["model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json", *rng]


def resume_identity(cfg, inputs):
    payload = json.dumps([cfg, inputs], sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def validate_resume(path, output, identity, world):
    if (path.parent != output or (output / "best").exists()
            or not path.name.startswith("checkpoint-") or not path.name[11:].isdigit()):
        raise ValueError("Resume requires a checkpoint from the same unfinished experiment")
    if any(
        f.parent.name[11:].isdigit() and int(f.parent.name[11:]) > int(path.name[11:])
        for f in output.glob("checkpoint-*/complete.json")
    ):
        raise ValueError("Resume from the latest complete checkpoint")
    meta = json.loads((path / "complete.json").read_bytes())
    saved = json.loads((path / "trainer_state.json").read_bytes())
    if (meta["identity"] != identity or path.name != f"checkpoint-{saved['global_step']}"
            or saved["global_step"] >= saved["max_steps"]):
        raise ValueError("Configuration or inputs changed, or training already completed")
    for name in resume_files(world):
        if (path / name).stat().st_size != meta["sizes"][name]:
            raise ValueError(f"Incomplete training state: {name}")


class MarkComplete(TrainerCallback):
    def __init__(self, identity):
        self.identity = identity

    def on_save(self, args, state, control, **kwargs):
        # Trainer saves the per-rank RNG files separately.
        if dist.is_initialized():
            dist.barrier()
        if state.is_world_process_zero:
            directory = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            sizes = {name: (directory / name).stat().st_size for name in resume_files(args.world_size)}
            marker = directory / "complete.json"
            tmp = marker.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(identity=self.identity, sizes=sizes)), encoding="utf8")
            tmp.replace(marker)


class STTrainer(Trainer):
    def _trainable(self):
        # One copy per tied parameter. Frozen tensors come from the verified initializer.
        return {name: p for name, p in self.model.named_parameters() if p.requires_grad}

    def _save(self, output_dir=None, state_dict=None):
        directory = Path(output_dir or self.args.output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "complete.json").exists():
            raise FileExistsError(f"Refusing to overwrite a completed checkpoint in {directory}")
        values = {name: p.detach().cpu().contiguous() for name, p in self._trainable().items()}
        save_file(values, str(directory / "model.safetensors"))

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        values = load_file(str(Path(resume_from_checkpoint) / "model.safetensors"))
        params = self._trainable()
        if values.keys() != params.keys() or any(
            p.shape != values[name].shape or p.dtype != values[name].dtype
            for name, p in params.items()
        ):
            raise ValueError("Incompatible trainable parameter set")
        with torch.no_grad():
            for name, p in params.items():
                p.copy_(values[name])

    def create_optimizer(self):
        if self.optimizer is None:
            options = self.model.offline.cfg["training"]["optimizer"]
            self.optimizer = torch.optim.AdamW(
                self.model.optimizer_groups(),
                betas=tuple(options["betas"]),
                eps=options["eps"],
                fused=options["fused"] and self.args.device.type == "cuda",
            )
        return self.optimizer


def strip_source_paths(stage):
    """Remove machine-local load provenance from exported HF metadata."""
    def clean(value):
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k not in {"name_or_path", "_name_or_path"}}
        return value

    for name in ("config.json", "generation_config.json", "tokenizer_config.json",
                 "processor_config.json", "preprocessor_config.json"):
        path = stage / name
        if path.is_file():
            original = json.loads(path.read_bytes())
            sanitized = clean(original)
            if original != sanitized:
                path.write_text(json.dumps(sanitized, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def export(model, cfg, output, step, streaming):
    """Export only the terminal model. Never bake local paths into adapter metadata."""
    with tempfile.TemporaryDirectory(dir=output, prefix=".export-") as tmp:
        stage = Path(tmp) / "best"
        if cfg["model"].get("backend") == BACKEND:
            save_adapter(model.offline, stage)
        else:
            base = model.offline.base
            if not streaming:
                base.to(dtype=torch.bfloat16)
            base.save_pretrained(stage, safe_serialization=True)
            model.offline.processor.save_pretrained(stage)
            strip_source_paths(stage)
        tr = cfg["training"]
        summary = dict(
            size=SIZE,
            task=cfg["task"]["type"],
            profile=cfg["experiment"].get("profile", "portable"),
            selection="terminal_step",
            step=step,
            seed=cfg["experiment"]["seed"],
            epochs=tr["epochs"],
            global_batch=tr["expected_global_batch_size"],
            learning_rate=tr["optimizer"]["learning_rate"],
            scheduler=tr["scheduler"],
        )
        if streaming:
            model.native_gate.dump(stage)
            summary.update(
                training_view=tr["native_views"]["kind"],
                trajectory=cfg["data"].get("trajectory", "adaptive"),
                grouping=tr["tick_due"]["mode"],
                replay=tr["tick_due"]["noise"],
            )
            options = dict(
                cfg["streaming"],
                sample_rate=cfg["data"]["audio"]["sample_rate"],
                max_new_tokens=512,
                epochs=tr["epochs"],
                devices=cfg["runtime"]["world_size"],
                per_device_batch=tr["micro_batch_size_per_gpu"],
                seed=cfg["experiment"]["seed"],
                accumulation=tr["gradient_accumulation_steps"],
                training_view=summary["training_view"],
                trajectory=summary["trajectory"],
            )
            meta = dict(
                checkpoint=f"checkpoint-{step}", version=StreamProtocol.version, options=options,
                training_view=summary["training_view"], trajectory=summary["trajectory"],
                selection=summary["selection"],
            )
            (stage / "stream_config.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
        (stage / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        stage.rename(output / "best")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--view", choices=("write", "raw"), help="Override the cached training view")
    ap.add_argument("--name", help="Sibling experiment directory for a new run on the same cache")
    ap.add_argument("--save-steps", type=int, default=0, help="Optional checkpoint interval in updates")
    ap.add_argument("--resume-from-checkpoint", type=Path, help="Trusted local checkpoint-N directory")
    ap.add_argument(
        "--check-only", action="store_true", help="Check model/data binding without loading weights"
    )
    args = ap.parse_args()
    if not __debug__:
        ap.error("Run without Python optimization flags")
    if args.save_steps < 0:
        ap.error("--save-steps must be nonnegative")
    resume = args.resume_from_checkpoint.resolve() if args.resume_from_checkpoint else None
    override = {"experiment.name": json.dumps(args.name)} if args.name else None
    cfg = load_config(args.config, overrides=override)
    streaming = cfg["task"]["type"] == "streaming_s2tt"
    if args.view:
        if not streaming:
            ap.error("--view requires streaming training")
        cfg["training"]["native_views"]["kind"] = args.view
    if (SIZE == "30B") != (cfg["model"].get("backend") == BACKEND):
        ap.error("Set PYTHONPATH to the matching backends/<size> directory")
    if streaming and cfg["streaming"]["protocol"] != StreamProtocol.version:
        ap.error("Incompatible streaming protocol")
    data = IndexedDataset(Path(cfg["data"]["prepared_dir"]) / "train.jsonl")
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    output = Path(cfg["_output_dir"])
    save_steps = args.save_steps
    identity = None
    if rank == 0:
        if streaming:
            inputs = verify(cfg, len(data))
        elif save_steps or resume:
            inputs = fingerprint(cfg["model"]["path"], Path(cfg["data"]["prepared_dir"]))
        elif not (Path(cfg["model"]["path"]) / "config.json").is_file():
            ap.error("Missing offline model configuration")
        if save_steps or resume:
            identity = resume_identity(cfg, inputs)
        if resume:
            validate_resume(resume, output, identity, cfg["runtime"]["world_size"])
    if args.check_only:
        print(f"Checked {len(data)} indexed examples for {SIZE}")
        return
    if world != cfg["runtime"]["world_size"]:
        ap.error("torchrun world size must match runtime.world_size")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=2))
    try:
        if rank == 0 and not resume:
            output.mkdir(parents=True)
        if world > 1:
            dist.barrier()
        seed = cfg["experiment"]["seed"]
        set_seed(seed)
        if streaming:
            model = load_streaming_model(cfg, device, for_training=True)
            collator = ChatMLCollator(model.processor, cfg)
        else:
            model = OfflineObjective(load_model(cfg, device, for_training=True))
            collator = OfflineSTCollator(model.offline.processor, cfg)
        tr = cfg["training"]
        loader = tr["dataloader"]
        args = TrainingArguments(
            output_dir=str(output),
            num_train_epochs=tr["epochs"],
            per_device_train_batch_size=tr["micro_batch_size_per_gpu"],
            gradient_accumulation_steps=tr["gradient_accumulation_steps"],
            bf16=True,
            average_tokens_across_devices=True,
            remove_unused_columns=False,
            eval_strategy="no",
            save_strategy="steps" if save_steps else "no",
            save_steps=save_steps or 500,
            logging_steps=cfg["logging"]["log_steps"],
            logging_first_step=True,
            report_to=[],
            ddp_find_unused_parameters=False,
            ddp_timeout=7200,
            dataloader_num_workers=loader["workers_per_rank"],
            dataloader_pin_memory=loader["pin_memory"],
            dataloader_persistent_workers=loader["persistent_workers"],
            dataloader_prefetch_factor=loader["prefetch_factor"]
            if loader["workers_per_rank"]
            else None,
            lr_scheduler_type=tr["scheduler"]["type"],
            lr_scheduler_kwargs={
                key: tr["scheduler"][key] for key in ("min_lr_rate",) if key in tr["scheduler"]
            },
            warmup_ratio=tr["scheduler"]["warmup_ratio"],
            max_grad_norm=tr["max_grad_norm"],
            seed=seed,
            data_seed=seed,
        )
        trainer = STTrainer(
            model=model, args=args, data_collator=collator, train_dataset=data,
            callbacks=[MarkComplete(identity)] if save_steps else [],
        )
        trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        if rank == 0:
            trainer.save_state()
            export(model, cfg, output, trainer.state.global_step, streaming)
        if world > 1:
            dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
