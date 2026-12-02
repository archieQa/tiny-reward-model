from __future__ import annotations

import math

import pytest
import torch

from tests.conftest import make_pairs
from trm import baselines
from trm.data import Pair
from trm.loss import bradley_terry_loss, pairwise_accuracy


def test_length_and_overlap_scorers() -> None:
    assert baselines.length("q", "abcd") == 4.0
    assert baselines.prompt_overlap("how do I cook rice", "cook the rice") == 2 / 3
    assert baselines.prompt_overlap("q", "") == 0.0


def test_accuracy_counts_ties_as_half() -> None:
    pairs = [Pair(pair_id="a", prompt="q", chosen="long answer", rejected="short")]
    assert baselines.accuracy(pairs, baselines.length) == 1.0
    assert baselines.accuracy(pairs, lambda p, r: 0.0) == 0.5
    assert baselines.accuracy([], baselines.length) == 0.0


def test_random_baseline_is_seeded_and_near_half() -> None:
    pairs = make_pairs(2000)
    a = baselines.accuracy(pairs, baselines.random_scorer(1))
    assert a == baselines.accuracy(pairs, baselines.random_scorer(1))
    assert 0.45 < a < 0.55


def test_bradley_terry_known_values() -> None:
    zero = torch.zeros(4)
    assert math.isclose(float(bradley_terry_loss(zero, zero)), math.log(2), rel_tol=1e-6)
    good = bradley_terry_loss(torch.tensor([3.0]), torch.tensor([0.0]))
    bad = bradley_terry_loss(torch.tensor([0.0]), torch.tensor([3.0]))
    assert float(good) < math.log(2) < float(bad)


def test_bradley_terry_is_stable_for_huge_margins() -> None:
    loss = bradley_terry_loss(torch.tensor([-1000.0]), torch.tensor([1000.0]))
    assert math.isfinite(float(loss)) and math.isclose(float(loss), 2000.0, rel_tol=1e-4)


def test_pairwise_accuracy() -> None:
    assert pairwise_accuracy(
        torch.tensor([1.0, 0.0, 2.0]), torch.tensor([0.0, 1.0, 1.0])
    ) == pytest.approx(2 / 3)
