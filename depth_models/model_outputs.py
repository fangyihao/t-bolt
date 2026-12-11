"""Shared CausalLM return contract and masked next-token loss."""
from typing import Any, NamedTuple
import torch
from torch.nn import functional as F


class CausalLMResult(NamedTuple):
    output: Any
    stats: Any
    total_loss: torch.Tensor

    @property
    def logits(self):
        return self.output.logits

    @property
    def task_loss(self):
        return self.output.loss

    @property
    def auxiliary_loss(self):
        return self.total_loss - self.task_loss

    @property
    def auxiliary_losses(self):
        """Weighted terms included in total_loss; empty when none are used."""
        return self.stats.objective_components

    @property
    def routing_statistics(self):
        return self.stats


def causal_ce(logits, labels=None, *, next_token_labels=None):
    """HF-style labels, or an explicit next-token target for every input row."""
    if labels is not None and next_token_labels is not None:
        raise ValueError("Supply labels or next_token_labels, not both")
    targets = next_token_labels if next_token_labels is not None else labels
    if targets is None:
        return logits.sum() * 0
    if targets.shape != logits.shape[:2]:
        raise ValueError("Targets must have the same batch/sequence shape as logits")
    if next_token_labels is None:
        logits, targets = logits[:, :-1], targets[:, 1:]
    target = targets.reshape(-1)
    if not (target != -100).any():
        return logits.sum() * 0
    return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), target, ignore_index=-100)
