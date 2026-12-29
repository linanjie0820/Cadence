"""Concurrent acoustic encoding with reusable streams and private history per recording."""

import logging
from collections import deque

import numpy as np
import torch

from .block_causal import (
    BLOCK,
    BlockFrontend,
    history_blocks,
    attend,
    encode_recording,
    project_audio,
)


def _step(tower, x, past, fresh):
    for j, layer in enumerate(tower.layers):
        history = [(past[j, 0], past[j, 1])] if past.shape[3] else []
        x = attend(layer, x, history)
        k, v = history[-1]
        fresh[j, 0].copy_(k)
        fresh[j, 1].copy_(v)
    return project_audio(tower, x)


def _recoverable_capture_error(exc):
    # capture_end may wrap the cuBLAS error that invalidated capture.
    while exc.__context__ is not None:
        exc = exc.__context__
    if not isinstance(exc, RuntimeError):
        return False
    message = str(exc).lower()
    return any(
        reason in message
        for reason in (
            "cublas_status_internal_error",
            "operation not permitted when stream is capturing",
            "operation failed due to a previous error during capture",
        )
    )


class _Lane:
    def __init__(self, device, allow_capture):
        self.stream = torch.cuda.Stream(device=device)
        self.graphs = {}
        self.allow_capture = allow_capture

    def step(self, tower, x, past, full):
        attn = tower.layers[0].self_attn
        shape = (len(tower.layers), 2, attn.num_heads, len(x), attn.head_dim)
        if not full:
            fresh = x.new_empty(shape)
            return _step(tower, x, past, fresh), fresh
        # Preserve the real query and history lengths: padding can change BF16 numerics.
        amp_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else None
        key = (len(x), past.shape[3], x.dtype, amp_dtype, torch.is_inference_mode_enabled())
        if key not in self.graphs and not self.allow_capture:
            # An unseen shape or inference mode keeps its exact eager computation.
            fresh = x.new_empty(shape)
            return _step(tower, x, past, fresh), fresh
        if key not in self.graphs:
            src, kv, fresh = x.clone(), past.clone(), x.new_empty(shape)
            _step(tower, src, kv, fresh)
            # Finish handle/workspace initialization on the exact stream and shape.
            self.stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin()
            try:
                try:
                    out = _step(tower, src, kv, fresh)
                finally:
                    graph.capture_end()
            except RuntimeError as exc:
                if not _recoverable_capture_error(exc):
                    raise
                # Never replay a partially recorded graph or reuse its output.
                # The eager warmup used the same input, but capture may have touched fresh.
                self.stream.synchronize()
                self.graphs[key] = None
                logging.getLogger(__name__).warning(
                    "Audio graph capture unavailable on %s for %s; using eager encoder for this shape",
                    x.device,
                    key,
                    exc_info=True,
                )
            else:
                self.graphs[key] = graph, src, kv, fresh, out
        if self.graphs[key] is None:
            fresh = x.new_empty(shape)
            return _step(tower, x, past, fresh), fresh
        graph, src, kv, fresh, out = self.graphs[key]
        src.copy_(x)
        kv.copy_(past)
        graph.replay()
        return out.clone(), fresh.clone()


@torch.no_grad()
def encode_recordings(offline, waves, block=BLOCK, max_lanes=None):
    if not waves or any(len(w) == 0 for w in waves):
        raise ValueError("Expected nonempty recordings")
    tower = offline.base.thinker.audio_tower
    device = tower.proj2.weight.device
    if device.type != "cuda":
        return [encode_recording(offline, wave, block) for wave in waves]
    if any(p.requires_grad for p in tower.parameters()):
        raise ValueError("Parallel audio replay requires a frozen tower")
    lanes = getattr(offline, "_audio_graph_lanes", None)
    if lanes is None:
        lanes = offline._audio_graph_lanes = []
    if max_lanes is not None and (type(max_lanes) is not int or max_lanes < 1):
        raise ValueError("max_lanes must be a positive integer")
    count = min(len(waves), max_lanes or len(waves))
    while len(lanes) < count:
        lanes.append(
            _Lane(device, allow_capture=not getattr(offline, "_audio_graphs_sealed", False))
        )
    record_lanes = [lanes[i % count] for i in range(len(waves))]
    caller = torch.cuda.current_stream(device)
    fronts = [BlockFrontend(offline, block) for wave in waves]
    history = [deque() for wave in waves]
    outputs = [[] for wave in waves]
    for lane in lanes[:count]:
        lane.stream.wait_stream(caller)
    attn = tower.layers[0].self_attn
    empty_shape = (len(tower.layers), 2, attn.num_heads, 0, attn.head_dim)
    for begin in range(0, max(map(len, waves)), block):
        for i, wave in enumerate(waves):
            if begin >= len(wave):
                continue
            piece = wave[begin : begin + block]
            lane = record_lanes[i]
            with torch.cuda.stream(lane.stream):
                x = fronts[i].push(piece)
                if not len(x):
                    continue
                keep = history_blocks(block, len(piece))
                while len(history[i]) > keep:
                    history[i].popleft()
                past = (
                    torch.cat(list(history[i]), dim=3) if history[i] else x.new_empty(empty_shape)
                )
                out, fresh = lane.step(tower, x, past, len(piece) == block)
                history[i].append(fresh)
                outputs[i].append(out)
    result = []
    for lane, pieces in zip(record_lanes, outputs):
        with torch.cuda.stream(lane.stream):
            value = torch.cat(pieces)
        caller.wait_stream(lane.stream)
        value.record_stream(caller)
        result.append(value)
    return result


@torch.no_grad()
def prepare_acoustic_graphs(offline, blocks, max_lanes):
    """Record full-block shapes before Trainer starts its prefetch and CUDA threads."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for block in sorted(blocks):
            n = block * (1 + history_blocks(block, block))
            wave = np.zeros(n, dtype=np.float32)
            encode_recordings(offline, [wave] * max_lanes, block, max_lanes=max_lanes)
    # The policy belongs to this model, including streams allocated after graph eviction.
    offline._audio_graphs_sealed = True
    lanes = offline._audio_graph_lanes
    for lane in lanes:
        lane.allow_capture = False
    captured = sum(v is not None for lane in lanes for v in lane.graphs.values())
    print(
        f"Acoustic encoder ready: {len(lanes)} streams, {captured} prebuilt CUDA graphs; "
        "unseen shapes run eagerly",
        flush=True,
    )
