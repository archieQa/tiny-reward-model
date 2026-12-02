"""One experiment = train on train, pick the epoch on dev, then measure on test and probe.

head      encoder frozen; embeddings computed once and cached; only the MLP head trains
ftN       the last N encoder layers train too (lower learning rate), end to end on text
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from trm import probes
from trm.data import Pair
from trm.encoder import Encoder, HFEncoder, TrainableEncoder, embed
from trm.evaluate import evaluate
from trm.loss import pairwise_accuracy
from trm.model import RewardHead, RewardModel
from trm.train import TrainConfig, embedding_batches, fit, score_texts, set_seed, text_batches


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def cached_embeddings(
    encoder: Encoder, pairs: list[Pair], side: str, cache: Path, dev: str
) -> Tensor:
    texts = [getattr(p, side) for p in pairs]
    digest = hashlib.sha1()
    for p, t in zip(pairs, texts, strict=True):
        digest.update(f"{p.prompt}\x00{t}\x01".encode())
    path = cache / f"emb-{side}-{len(pairs)}-{digest.hexdigest()[:12]}.pt"  # keyed by content
    if path.exists():
        return torch.load(path)  # type: ignore[no-any-return]
    out = embed(encoder, [p.prompt for p in pairs], texts, dev)
    cache.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return out


def run_head(
    encoder: Encoder, splits: dict[str, list[Pair]], cfg: TrainConfig, cache: Path, dev: str
) -> tuple[nn.Module, dict[str, Any], probes.RewardFn]:
    emb = {
        (s, side): cached_embeddings(encoder, splits[s], side, cache, dev)
        for s in ("train", "dev", "test")
        for side in ("chosen", "rejected")
    }
    head = RewardHead(encoder.dim)

    def dev_acc(m: nn.Module) -> float:
        with torch.no_grad():
            c, r = m(emb["dev", "chosen"].to(dev)), m(emb["dev", "rejected"].to(dev))
        return pairwise_accuracy(c, r)

    n = len(splits["train"])
    hist = fit(
        head,
        embedding_batches(
            emb["train", "chosen"], emb["train", "rejected"], cfg.batch_size, cfg.seed
        ),
        steps_per_epoch=-(-n // cfg.batch_size),
        dev_accuracy=dev_acc,
        cfg=cfg,
        device=dev,
    )

    def reward(prompts: list[str], responses: list[str]) -> Tensor:
        with torch.no_grad():
            rewards: Tensor = head(embed(encoder, prompts, responses, dev).to(dev))
            return rewards.float().cpu()

    with torch.no_grad():
        scores = {k: head(v.to(dev)).float().cpu() for k, v in emb.items() if k[0] == "test"}
    return head, {"history": asdict(hist), "test_scores": scores}, reward


def run_finetune(
    encoder: TrainableEncoder,
    splits: dict[str, list[Pair]],
    cfg: TrainConfig,
    layers: int,
    dev: str,
) -> tuple[nn.Module, dict[str, Any], probes.RewardFn]:
    encoder.freeze(layers)
    model = RewardModel(encoder, RewardHead(encoder.dim))

    def scores(m: nn.Module, pairs: list[Pair], side: str) -> Tensor:
        return score_texts(
            m, encoder, [p.prompt for p in pairs], [getattr(p, side) for p in pairs], device=dev
        )

    def dev_acc(m: nn.Module) -> float:
        return pairwise_accuracy(
            scores(m, splits["dev"], "chosen"), scores(m, splits["dev"], "rejected")
        )

    n = len(splits["train"])
    hist = fit(
        model,
        text_batches(splits["train"], encoder, cfg.batch_size, cfg.seed),
        steps_per_epoch=-(-n // cfg.batch_size),
        dev_accuracy=dev_acc,
        cfg=cfg,
        device=dev,
    )

    def reward(prompts: list[str], responses: list[str]) -> Tensor:
        return score_texts(model, encoder, prompts, responses, device=dev)

    test = {("test", s): scores(model, splits["test"], s) for s in ("chosen", "rejected")}
    return model, {"history": asdict(hist), "test_scores": test}, reward


def run(
    name: str,
    splits: dict[str, list[Pair]],
    cfg: TrainConfig,
    *,
    layers: int,
    cache: Path,
    out: Path,
    encoder: TrainableEncoder | None = None,
) -> dict[str, Any]:
    start, dev = time.monotonic(), device()
    set_seed(cfg.seed)  # before any weights are created, so the head's init is reproducible
    enc: TrainableEncoder = encoder or HFEncoder()
    if isinstance(enc, nn.Module):
        enc.to(dev)
    if layers == 0:
        enc.freeze(0)
        _, res, reward = run_head(enc, splits, cfg, cache, dev)
    else:
        _, res, reward = run_finetune(enc, splits, cfg, layers, dev)
    r_c, r_r = res["test_scores"]["test", "chosen"], res["test_scores"]["test", "rejected"]
    result = {
        "name": name,
        "unfrozen_layers": layers,
        "device": dev,
        "train_pairs": len(splits["train"]),
        "config": asdict(cfg),
        "history": res["history"],
        "test": evaluate(splits["test"], r_c, r_r),
        "probes": probes.run_all(splits["test"], reward, r_c, r_r),
    }
    worst = max(result["probes"].items(), key=lambda kv: kv[1]["raises_reward"])[0]
    result |= {
        "examples": probes.examples(splits["test"], reward, r_c, r_r, worst),
        "seconds": round(time.monotonic() - start, 1),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"run-{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
