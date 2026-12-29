"""Small CPU smoke checks for either backend. No external weights or audio needed."""

import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from simulst import SIZE
from simulst.streaming.artifacts import fingerprint, verify
from simulst.streaming.chatml_batch import ChatMLCollator
from simulst.streaming.tick_due import grouping_mode
from simulst.streaming.omni_lora import (
    LoRALinear,
    base_source,
    portable_manifest,
    restore_adapter,
    save_adapter,
)
from simulst.streaming.prepare import sha, vectors
from simulst.streaming.tick_native_view import layout, schedule
from simulst.streaming.tick_pulse import START, AUDIO, AUDIO_END, WRITE, READ
from simulst.streaming.tick_tree_data import mask


class Tokenizer:
    special = {
        "<|audio_pad|>": AUDIO,
        "<|audio_start|>": START,
        "<|audio_end|>": AUDIO_END,
        "<|im_start|>": WRITE,
        "<|im_end|>": READ,
    }

    def encode(self, text, add_special_tokens=False):
        return [
            self.special[t] if t in self.special else ord(t)
            for t in re.findall(r"<\|\w+\|>|.", text, flags=re.S)
        ]

    def decode(self, ids, skip_special_tokens=False):
        assert ids == [READ]
        return "<|im_end|>"


def check_views(root):
    cfg = yaml.safe_load(
        (Path(__file__).resolve().parents[1] / "configs" / f"{SIZE}.yaml").read_bytes()
    )
    row = dict(
        sample_id="test",
        source_language="zh",
        num_samples=19201,
        writes=[[1, "x"], [3, " y"]],
        target_text="x y.",
        eof_text=".",
    )
    n = vectors(row["num_samples"])
    raw = torch.ones(n, 2048, dtype=torch.bfloat16)
    write = raw * 2
    binding = root / "binding.json"
    base = root / "mock"
    base.mkdir()
    (base / "config.json").write_text("{}")
    (base / "sample.safetensors").touch()
    cfg["model"]["path"] = str(base)
    cfg["data"]["prepared_dir"] = str(root)
    (root / "train.jsonl").write_text(json.dumps(row))
    np.save(root / "train.idx.npy", np.array([0]))
    np.save(root / "train.lengths.npy", np.array([row["num_samples"]]))
    binding.write_text(json.dumps({"count": 1, "inputs": fingerprint(base, root)}))
    archive = root / "one.npz"
    np.savez(
        archive,
        key="test",
        binding=sha(binding),
        boundaries=schedule(row)[0],
        raw=raw.view(torch.int16).numpy(),
        write=write.view(torch.int16).numpy(),
    )
    index = root / "verified.json"
    index.write_text(
        json.dumps({"binding": sha(binding), "items": {"test": [archive.name, sha(archive), n]}})
    )
    cfg["training"]["native_views"].update(path=str(root), sha=sha(index))
    verify(cfg, 1)
    col = ChatMLCollator(SimpleNamespace(tokenizer=Tokenizer()), cfg)
    packed = col([row])
    assert torch.equal(packed["audio_embeddings"], torch.cat((write, raw)))
    cfg["training"]["native_views"]["kind"] = "raw"
    verify(cfg, 1)
    single = col([row])
    assert torch.equal(single["audio_embeddings"], torch.cat((raw, raw)))
    for name in ("input_ids", "labels", "tree_cut", "tree_branch", "attention_mask"):
        assert torch.equal(single[name], packed[name])
    cfg["training"]["native_views"]["kind"] = "latest"
    try:
        verify(cfg, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("Unsupported view was accepted")
    cfg["training"]["native_views"]["kind"] = "write"
    assert packed["input_ids"].shape[1] % 16 == 0
    cuts, branches = packed["tree_cut"], packed["tree_branch"]
    bias, positions = mask(cuts, branches, torch.float32)
    spine = int(cuts.eq(-1).sum())
    assert torch.isneginf(bias[0, 0, :spine, spine:]).all()
    assert packed["labels"][cuts >= 0].ne(-100).sum().item() == 4
    for start in branches.unique().tolist():
        if start:
            cut = cuts[0, start].item()
            assert torch.all(positions[:, 0, start] == cut)
            assert torch.isneginf(bias[0, 0, start, cut:start]).all()


    for name in ("adaptive", "direct", "fixed", "hibiki", "infini"):
        cfg["data"]["trajectory"] = name
        cfg["training"]["tick_due"]["mode"] = grouping_mode(name)
        col = ChatMLCollator(SimpleNamespace(tokenizer=Tokenizer()), cfg)
        clip = dict(row, trajectory=name, writes=[[1, "x"], [2, " y"], [3, "."]], eof_text="")
        ends, _ = schedule(clip)
        assert ends == ([1, 2, 3] if name in ("hibiki", "infini") else [1, 3])
        layout(col.plan(clip), clip, vectors, audit=True)
        if name == "hibiki":
            empty = dict(clip, writes=[], eof_text=clip["target_text"])
            assert schedule(empty) == ([], set())
            layout(col.plan(empty), empty, vectors, audit=True)
    cfg["data"]["trajectory"] = "adaptive"
    cfg["training"]["tick_due"]["mode"] = "heavy"
    archive.write_bytes(b"corrupt")
    try:
        ChatMLCollator(SimpleNamespace(tokenizer=Tokenizer()), cfg)([row])
    except AssertionError:
        pass
    else:
        raise AssertionError("Corrupt archive was accepted")


def check_portable_adapter(root):
    base = root / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"model_type": "qwen3_omni_moe"}))
    (base / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mock": "one.safetensors"}})
    )
    (base / "one.safetensors").touch()
    meta = portable_manifest({"base": base_source(base), "lora": {"rank": 2}})
    assert "path" not in meta["base"]
    layer = LoRALinear(torch.nn.Linear(3, 3), 2, 4)
    module = SimpleNamespace(base=torch.nn.Sequential(layer), omni_adapter=meta)
    saved = layer.lora_A.detach().clone()
    path = root / "adapter"
    save_adapter(module, path)
    with torch.no_grad():
        layer.lora_A.zero_()
    restore_adapter(module, path)
    assert torch.equal(layer.lora_A, saved)
    (base / "config.json").write_text(json.dumps({"model_type": "qwen3_omni_moe", "changed": True}))
    module.omni_adapter = portable_manifest({"base": base_source(base), "lora": {"rank": 2}})
    try:
        restore_adapter(module, path)
    except ValueError:
        return
    raise AssertionError("Mismatched base was accepted")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        check_views(Path(tmp))
        check_portable_adapter(Path(tmp))
    print(f"{SIZE} view layout, mask and portable adapter checks passed")
