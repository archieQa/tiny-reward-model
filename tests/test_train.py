from __future__ import annotations

import torch
from torch import nn

from tests.conftest import FakeEncoder, make_pairs
from trm.data import Pair
from trm.encoder import embed, mean_pool
from trm.loss import pairwise_accuracy
from trm.model import RewardHead, RewardModel
from trm.train import (
    TrainConfig,
    embedding_batches,
    fit,
    param_groups,
    schedule,
    score_texts,
    set_seed,
    text_batches,
)


def test_schedule_warms_up_then_decays_to_zero() -> None:
    assert schedule(0, 100, 10) == 0.1
    assert schedule(9, 100, 10) == 1.0
    assert schedule(10, 100, 10) == 1.0
    assert 0.0 <= schedule(99, 100, 10) < 0.01
    assert schedule(55, 100, 10) == 0.5


def test_mean_pool_ignores_padding() -> None:
    hidden = torch.tensor([[[1.0], [3.0], [100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert mean_pool(hidden, mask).item() == 2.0


def _embeddings(enc: FakeEncoder, pairs: list[Pair]) -> tuple[torch.Tensor, torch.Tensor]:
    prompts = [p.prompt for p in pairs]
    return (
        embed(enc, prompts, [p.chosen for p in pairs], "cpu", batch_size=8),
        embed(enc, prompts, [p.rejected for p in pairs], "cpu", batch_size=8),
    )


def test_head_overfits_a_small_set(encoder: FakeEncoder, pairs: list[Pair]) -> None:
    """The loop must be able to learn: 48 separable pairs → near-perfect train accuracy."""
    c, r = _embeddings(encoder, pairs)
    head = RewardHead(encoder.dim, hidden=32, dropout=0.0)
    cfg = TrainConfig(lr=1e-2, epochs=30, batch_size=8, patience=30)

    def acc(m: nn.Module) -> float:
        with torch.no_grad():
            return pairwise_accuracy(m(c), m(r))

    hist = fit(
        head,
        embedding_batches(c, r, 8, 0),
        steps_per_epoch=6,
        dev_accuracy=acc,
        cfg=cfg,
        device="cpu",
    )
    assert acc(head) >= 0.95
    assert hist.train_loss[-1] < hist.train_loss[0]
    assert len(hist.train_loss) == 6 * len(hist.dev_accuracy)


def test_fit_is_deterministic(encoder: FakeEncoder, pairs: list[Pair]) -> None:
    c, r = _embeddings(encoder, pairs)
    cfg = TrainConfig(epochs=2, batch_size=8)
    losses = []
    for _ in range(2):
        set_seed(0)
        head = RewardHead(encoder.dim)
        losses.append(
            fit(
                head,
                embedding_batches(c, r, 8, 0),
                steps_per_epoch=6,
                dev_accuracy=lambda m: 0.5,
                cfg=cfg,
                device="cpu",
            ).train_loss
        )
    assert losses[0] == losses[1]


def test_early_stopping_restores_the_best_epoch(encoder: FakeEncoder, pairs: list[Pair]) -> None:
    c, r = _embeddings(encoder, pairs)
    scores = iter([0.9, 0.5, 0.4, 0.3])
    head = RewardHead(encoder.dim)
    snapshots = []

    def dev(m: nn.Module) -> float:
        snapshots.append({k: v.clone() for k, v in m.state_dict().items()})
        return next(scores)

    hist = fit(
        head,
        embedding_batches(c, r, 8, 0),
        steps_per_epoch=6,
        dev_accuracy=dev,
        cfg=TrainConfig(epochs=10, patience=2),
        device="cpu",
    )
    assert hist.dev_accuracy == [0.9, 0.5, 0.4] and hist.best_epoch == 0
    assert all(torch.equal(v, snapshots[0][k]) for k, v in head.state_dict().items())


def test_param_groups_give_the_encoder_a_smaller_lr(encoder: FakeEncoder) -> None:
    encoder.freeze(1)
    model = RewardModel(encoder, RewardHead(encoder.dim))
    groups = param_groups(model, TrainConfig(lr=1e-3, encoder_lr=1e-5))
    assert [g["lr"] for g in groups] == [1e-3, 1e-5]
    encoder.freeze(0)
    assert len(param_groups(model, TrainConfig())) == 1


def test_batches_cover_every_pair_once_per_epoch(encoder: FakeEncoder) -> None:
    c = torch.arange(10.0).unsqueeze(1)
    seen = torch.cat([b[0] for b in embedding_batches(c, c, 3, 0)(0)]).squeeze(1)
    assert sorted(seen.tolist()) == list(range(10))
    pairs = make_pairs(7)
    texts = list(text_batches(pairs, encoder, 3, 0)(0))
    assert sum(len(b[0]["input_ids"]) for b in texts) == 7


def test_finetune_model_trains_end_to_end(encoder: FakeEncoder, pairs: list[Pair]) -> None:
    encoder.freeze(1)
    model = RewardModel(encoder, RewardHead(encoder.dim, dropout=0.0))
    prompts = [p.prompt for p in pairs]

    def acc(m: nn.Module) -> float:
        c = score_texts(m, encoder, prompts, [p.chosen for p in pairs], device="cpu", batch_size=16)
        r = score_texts(
            m, encoder, prompts, [p.rejected for p in pairs], device="cpu", batch_size=16
        )
        return pairwise_accuracy(c, r)

    before = encoder.proj.weight.clone()
    fit(
        model,
        text_batches(pairs, encoder, 8, 0),
        steps_per_epoch=6,
        dev_accuracy=acc,
        cfg=TrainConfig(lr=1e-2, encoder_lr=1e-2, epochs=15, patience=15),
        device="cpu",
    )
    assert acc(model) >= 0.9
    assert not torch.equal(before, encoder.proj.weight)  # the unfrozen layer moved
    assert score_texts(model, encoder, [], [], device="cpu").numel() == 0
