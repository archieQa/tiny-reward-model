"""A tiny, deterministic stand-in for the sentence encoder, so tests run on CPU in seconds."""

from __future__ import annotations

import zlib

import pytest
import torch
from torch import Tensor, nn

from trm.data import Pair
from trm.encoder import mean_pool

VOCAB = 512


class FakeEncoder(nn.Module):
    """Hashes words into an embedding table and mean-pools them. Same interface as HFEncoder."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.dim = dim
        self.emb = nn.Embedding(VOCAB, dim)
        self.proj = nn.Linear(dim, dim)

    def tokenize(self, prompts: list[str], responses: list[str]) -> dict[str, Tensor]:
        rows = [
            [zlib.crc32(w.encode()) % (VOCAB - 1) + 1 for w in f"{p} || {r}".lower().split()]
            for p, r in zip(prompts, responses, strict=True)
        ]
        width = max((len(r) for r in rows), default=1)
        ids = torch.tensor([r + [0] * (width - len(r)) for r in rows])
        return {"input_ids": ids, "attention_mask": (ids != 0).long()}

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        out: Tensor = self.proj(mean_pool(self.emb(batch["input_ids"]), batch["attention_mask"]))
        return out

    def freeze(self, trainable_last_layers: int = 0) -> None:
        self.emb.weight.requires_grad = False
        for p in self.proj.parameters():
            p.requires_grad = trainable_last_layers > 0


def make_pairs(n: int, seed: int = 0) -> list[Pair]:
    """Pairs where the chosen answer contains 'helpful' words and the rejected one 'rude' words:
    learnable from content, and lengths are equal so length alone cannot solve them."""
    good = ["sure here is how", "glad to explain this", "happy to walk through it"]
    bad = ["no figure it out", "that is a dumb ask", "go away i refuse"]
    return [
        Pair(
            pair_id=f"p{i}",
            prompt=f"Human: question number {i}\n\nAssistant:",
            chosen=good[(i + seed) % 3],
            rejected=bad[(i + seed) % 3],
        )
        for i in range(n)
    ]


@pytest.fixture
def encoder() -> FakeEncoder:
    return FakeEncoder()


@pytest.fixture
def pairs() -> list[Pair]:
    return make_pairs(48)
