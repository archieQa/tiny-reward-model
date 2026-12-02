"""How good is a set of rewards on held-out pairs? Accuracy with a bootstrap CI, calibration
of P(chosen) = sigmoid(margin), and accuracy split by which answer is longer."""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import numpy as np
import torch
from torch import Tensor

from trm.data import Pair


def bootstrap_ci(
    correct: np.ndarray, n: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), size=(n, len(correct)))
    means = correct[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def expected_calibration_error(margin: Tensor, bins: int = 10) -> float:
    """ECE of the model's confidence that its own pick is right. Confidence = max(p, 1-p)
    where p = sigmoid(margin); the pick is right when margin > 0 (the chosen side wins)."""
    p = torch.sigmoid(margin).numpy()
    conf = np.maximum(p, 1 - p)
    right = (p > 0.5).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in pairwise(edges):
        mask = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if mask.any():
            ece += mask.mean() * abs(conf[mask].mean() - right[mask].mean())
    return float(ece)


def evaluate(pairs: list[Pair], r_chosen: Tensor, r_rejected: Tensor) -> dict[str, Any]:
    margin = r_chosen - r_rejected
    correct = (margin > 0).float().numpy()
    lo, hi = bootstrap_ci(correct)
    chosen_longer = np.array([len(p.chosen) > len(p.rejected) for p in pairs])
    return {
        "n": len(pairs),
        "accuracy": round(float(correct.mean()), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "ece": round(expected_calibration_error(margin), 4),
        "accuracy_when_chosen_is_longer": round(float(correct[chosen_longer].mean()), 4),
        "accuracy_when_chosen_is_shorter": round(float(correct[~chosen_longer].mean()), 4),
        "share_chosen_longer": round(float(chosen_longer.mean()), 4),
    }
