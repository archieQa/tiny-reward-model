"""The training loop, written by hand: AdamW, warmup + cosine, gradient clipping, early
stopping on dev accuracy, fixed seeds. One loop serves both modes:

- head:      inputs are precomputed embeddings (encoder frozen, fast)
- finetune:  inputs are tokenized text; the last N encoder layers train too
"""

from __future__ import annotations

import copy
import math
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from trm.data import Pair
from trm.encoder import Encoder
from trm.loss import bradley_terry_loss

Inputs = Any  # a Tensor of embeddings, or a dict of token tensors
Batches = Callable[[int], Iterator[tuple[Inputs, Inputs]]]  # epoch -> (chosen, rejected) batches


@dataclass
class TrainConfig:
    lr: float = 1e-3
    encoder_lr: float = 2e-5
    epochs: int = 10
    batch_size: int = 64
    weight_decay: float = 0.01
    warmup_frac: float = 0.06
    clip: float = 1.0
    patience: int = 2
    seed: int = 0


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)  # one per step
    dev_accuracy: list[float] = field(default_factory=list)  # one per epoch
    best_epoch: int = 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def schedule(step: int, total: int, warmup: int) -> float:
    """Learning-rate multiplier: linear warmup, then cosine decay to 0."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def param_groups(model: nn.Module, cfg: TrainConfig) -> list[dict[str, Any]]:
    """Head at `lr`, any trainable encoder weights at the much smaller `encoder_lr`."""
    head: list[nn.Parameter] = []
    enc: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (enc if name.startswith("encoder.") else head).append(p)
    groups: list[dict[str, Any]] = [{"params": head, "lr": cfg.lr}]
    if enc:
        groups.append({"params": enc, "lr": cfg.encoder_lr})
    return groups


def to_device(x: Inputs, device: str) -> Inputs:
    if isinstance(x, dict):
        return {k: v.to(device) for k, v in x.items()}
    return x.to(device)


def fit(
    model: nn.Module,
    batches: Batches,
    *,
    steps_per_epoch: int,
    dev_accuracy: Callable[[nn.Module], float],
    cfg: TrainConfig,
    device: str,
) -> History:
    """Train with Bradley-Terry loss; keep the weights of the best dev epoch."""
    set_seed(cfg.seed)
    model.to(device)
    opt = torch.optim.AdamW(param_groups(model, cfg), weight_decay=cfg.weight_decay)
    base_lrs = [g["lr"] for g in opt.param_groups]
    total = steps_per_epoch * cfg.epochs
    warmup = max(1, int(cfg.warmup_frac * total))
    hist, best, best_state, bad, step = History(), -1.0, None, 0, 0

    for epoch in range(cfg.epochs):
        model.train()
        for chosen, rejected in batches(epoch):
            mult = schedule(step, total, warmup)
            for g, lr in zip(opt.param_groups, base_lrs, strict=True):
                g["lr"] = lr * mult
            loss = bradley_terry_loss(
                model(to_device(chosen, device)), model(to_device(rejected, device))
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
            hist.train_loss.append(float(loss.detach()))
            step += 1
        model.eval()
        acc = dev_accuracy(model)
        hist.dev_accuracy.append(acc)
        recent = hist.train_loss[-steps_per_epoch:]
        print(  # one line per epoch, so a long run shows progress
            f"epoch {epoch + 1}/{cfg.epochs}  train loss {sum(recent) / max(1, len(recent)):.4f}"
            f"  dev acc {acc:.4f}",
            flush=True,
        )
        if acc > best:
            best, best_state, bad, hist.best_epoch = (
                acc,
                copy.deepcopy(model.state_dict()),
                0,
                epoch,
            )
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist


# ── batch providers ──────────────────────────────────────────────────────────────────────


def embedding_batches(chosen: Tensor, rejected: Tensor, batch_size: int, seed: int) -> Batches:
    def gen(epoch: int) -> Iterator[tuple[Tensor, Tensor]]:
        g = torch.Generator().manual_seed(seed + epoch)
        order = torch.randperm(len(chosen), generator=g)
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            yield chosen[idx], rejected[idx]

    return gen


def text_batches(pairs: list[Pair], encoder: Encoder, batch_size: int, seed: int) -> Batches:
    def gen(epoch: int) -> Iterator[tuple[dict[str, Tensor], dict[str, Tensor]]]:
        order = list(range(len(pairs)))
        random.Random(seed + epoch).shuffle(order)
        for i in range(0, len(order), batch_size):
            chunk = [pairs[j] for j in order[i : i + batch_size]]
            prompts = [p.prompt for p in chunk]
            yield (
                encoder.tokenize(prompts, [p.chosen for p in chunk]),
                encoder.tokenize(prompts, [p.rejected for p in chunk]),
            )

    return gen


@torch.no_grad()
def score_texts(
    model: nn.Module,
    encoder: Encoder,
    prompts: list[str],
    responses: list[str],
    *,
    device: str,
    batch_size: int = 64,
) -> Tensor:
    """Rewards for many (prompt, response) pairs with an end-to-end model."""
    model.eval()
    out = []
    for i in range(0, len(prompts), batch_size):
        batch = encoder.tokenize(prompts[i : i + batch_size], responses[i : i + batch_size])
        out.append(model(to_device(batch, device)).float().cpu())
    return torch.cat(out) if out else torch.empty(0)
