"""Loss numerators, with no implicit microbatch/rank averaging."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class TokenLoss:
    nll_sum: torch.Tensor
    token_count: int
    body_nll: torch.Tensor
    body_tokens: int
    eot_nll: torch.Tensor
    eot_tokens: int


def count_target_tokens(labels: torch.Tensor) -> int:
    return int(labels[..., 1:].ne(-100).sum().item())


def token_loss_sums(logits: torch.Tensor, labels: torch.Tensor, eos_token_id: int) -> TokenLoss:
    """Standard causal shift; compute CE in FP32 even during BF16 autocast."""
    shifted = labels[..., 1:].contiguous()
    valid = shifted.ne(-100)
    selected_labels = shifted[valid]
    # Do not upcast a long audio prefix's 150k-vocabulary logits to FP32 when
    # those positions are masked. This is mathematically identical to ignore_index.
    selected_logits = logits[..., :-1, :][valid].float()
    if not selected_labels.numel():
        zero = selected_logits.sum()
        return TokenLoss(zero, 0, zero, 0, zero, 0)
    losses = F.cross_entropy(selected_logits, selected_labels, reduction="none")
    eot = selected_labels.eq(eos_token_id)
    return TokenLoss(
        losses.sum(),
        int(selected_labels.numel()),
        losses[~eot].sum(),
        int((~eot).sum()),
        losses[eot].sum(),
        int(eot.sum()),
    )


def backward_scale(world_size: int, global_target_tokens: int) -> float:
    """DDP averages gradients: cancel its mean; do not divide by accumulation."""
    if global_target_tokens <= 0:
        raise ValueError("Optimizer step has no supervised target tokens")
    return world_size / global_target_tokens
