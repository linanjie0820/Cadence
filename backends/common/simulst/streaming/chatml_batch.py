"""Teacher forcing on one 400 ms grid with cached dual views."""

import torch
from .acoustic import updates
from .config import submission_hop
from .cadence import block_causal
from .prepare import vectors
from .protocol import StreamProtocol
from .tick_due import grouping_mode, simulate
from .tick_pulse import plan as pulse_plan
from .tick_native_view import batch


class ChatMLCollator:
    def __init__(self, processor, cfg):
        self.protocols = {src: StreamProtocol(processor, cfg, source=src) for src in ("en", "zh")}
        self.native = cfg["training"]["native_views"]
        self.trajectory = cfg["data"].get("trajectory", "adaptive")
        self.tick_due = cfg["training"]["tick_due"]
        self.due_supervision = cfg["training"]["due_supervision"]
        self.hop = submission_hop(cfg)
        self.causal = block_causal(cfg)
        self.max_length = cfg["streaming"]["max_sequence_tokens"]
        if (
            self.hop != 6400
            or self.tick_due != {"mode": grouping_mode(self.trajectory), "noise": "skip"}
            or not self.causal
            or not self.due_supervision
            or not cfg["streaming"]["source_end_turn"]
        ):
            raise ValueError("Expected 400 ms Cadence labels with the configured trajectory and replay")

    def plan(self, row, submit_ms=400):
        if submit_ms != 400:
            raise ValueError("Expected 400 ms submissions")
        if row.get("trajectory", "adaptive") != self.trajectory:
            raise ValueError("Manifest and configuration trajectories differ")
        writes, hidden, _ = simulate(row, **self.tick_due)
        protocol = self.protocols[row["source_language"]]
        ends = updates(row["num_samples"], self.hop)
        ids, labels = pulse_plan(protocol, writes, hidden, ends, vectors, row["eof_text"], True)
        return torch.tensor(ids), torch.tensor(labels)

    def __call__(self, records):
        return batch(self, records, None, 400, vectors)
