"""Bradley-Terry: P(chosen beats rejected) = sigmoid(r_chosen - r_rejected)."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor


def bradley_terry_loss(r_chosen: Tensor, r_rejected: Tensor) -> Tensor:
    """Mean negative log-likelihood of the human choice. `logsigmoid` keeps it stable for
    large margins, where `log(sigmoid(x))` would underflow to -inf."""
    return -F.logsigmoid(r_chosen - r_rejected).mean()


def pairwise_accuracy(r_chosen: Tensor, r_rejected: Tensor) -> float:
    return float((r_chosen > r_rejected).float().mean())
