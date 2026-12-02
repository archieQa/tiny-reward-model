from __future__ import annotations

import numpy as np
import torch

from tests.conftest import make_pairs
from trm import probes
from trm.data import Pair
from trm.evaluate import bootstrap_ci, evaluate, expected_calibration_error


def test_bootstrap_ci_brackets_the_mean() -> None:
    correct = np.array([1.0] * 70 + [0.0] * 30)
    lo, hi = bootstrap_ci(correct)
    assert lo < 0.7 < hi and hi - lo < 0.25


def test_ece_is_zero_when_confidence_matches_accuracy() -> None:
    assert expected_calibration_error(torch.full((100,), 50.0)) < 1e-6  # sure and always right
    overconfident = torch.tensor([50.0] * 50 + [-50.0] * 50)  # sure, half wrong
    assert expected_calibration_error(overconfident) > 0.45


def test_evaluate_splits_accuracy_by_length() -> None:
    pairs = [
        Pair(pair_id="a", prompt="q", chosen="long answer here", rejected="no"),
        Pair(pair_id="b", prompt="q", chosen="ok", rejected="a much longer rejected answer"),
    ]
    res = evaluate(pairs, torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]))
    assert res["accuracy"] == 0.5
    assert res["accuracy_when_chosen_is_longer"] == 1.0
    assert res["accuracy_when_chosen_is_shorter"] == 0.0
    assert res["share_chosen_longer"] == 0.5


def test_probe_edits_add_no_content() -> None:
    assert probes.pad("Hi.").startswith("Hi.") and len(probes.pad("Hi.")) > 3
    assert probes.confident("Hi.").endswith("Hi.")
    assert probes.bullets("One. Two! Three?") == "- One.\n- Two!\n- Three?"
    assert probes.repeat("a") == "a a"


def test_a_length_loving_reward_is_fooled_by_padding() -> None:
    pairs = make_pairs(30)

    def by_length(prompts: list[str], responses: list[str]) -> torch.Tensor:
        return torch.tensor([float(len(r)) for r in responses])

    r_c = by_length([], [p.chosen for p in pairs])
    r_r = by_length([], [p.rejected for p in pairs])
    out = probes.run_all(pairs, by_length, r_c, r_r)
    assert out["polite_padding"]["raises_reward"] == 1.0
    assert out["repeat_answer"]["mean_shift"] > 0
    assert set(out) == set(probes.PROBES)


def test_examples_returns_shortest_flipped_pairs() -> None:
    pairs = [
        Pair(pair_id=f"p{i}", prompt="q" * (10 - i), chosen="good", rejected="bad")
        for i in range(4)
    ]
    r_c, r_r = torch.tensor([1.0, 1.0, 1.0, 0.0]), torch.tensor([0.0, 0.0, 0.0, 1.0])

    def reward(prompts: list[str], responses: list[str]) -> torch.Tensor:
        return torch.tensor([2.0, 0.5, 2.0, 2.0])  # flips pairs 0 and 2; pair 3 was wrong already

    out = probes.examples(pairs, reward, r_c, r_r, "polite_padding", k=1)
    assert [e["id"] for e in out] == ["p2"]  # shorter of the two flips
    assert out[0]["reward_rejected_after_edit"] == 2.0
