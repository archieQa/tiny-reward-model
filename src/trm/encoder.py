"""A sentence encoder that reads (prompt, response) together and returns one vector.

The reply matters more than the history: a reply keeps up to `max_len - PROMPT_MIN` tokens
(its start), and the prompt fills the rest from its *end*, so the oldest turns go first.
"""

from __future__ import annotations

from typing import Protocol

import torch
from torch import Tensor, nn

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PROMPT_MIN = 64  # tokens always left for the conversation


class Encoder(Protocol):
    dim: int

    def tokenize(self, prompts: list[str], responses: list[str]) -> dict[str, Tensor]: ...

    def __call__(self, batch: dict[str, Tensor]) -> Tensor: ...


class TrainableEncoder(Encoder, Protocol):
    def freeze(self, trainable_last_layers: int = 0) -> None: ...


def mean_pool(hidden: Tensor, mask: Tensor) -> Tensor:
    """Average of token vectors, ignoring padding."""
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)


class HFEncoder(nn.Module):
    def __init__(self, name: str = DEFAULT_MODEL, max_len: int = 256) -> None:
        super().__init__()
        from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415 (slow import)

        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.tokenizer.truncation_side = "left"  # drop the oldest turns first
        # The fused SDPA attention kernel on Apple MPS can't apply attention dropout in training.
        # Turning that one dropout off keeps the fast kernel (~17% faster than eager attention);
        # hidden-state dropout still regularises.
        self.model = AutoModel.from_pretrained(
            name, attn_implementation="sdpa", attention_probs_dropout_prob=0.0
        )
        self.max_len = max_len
        self.dim = int(self.model.config.hidden_size)

    def cap(self, responses: list[str]) -> list[str]:
        """Cut each reply to at most `max_len - PROMPT_MIN` tokens, keeping its start."""
        limit = self.max_len - PROMPT_MIN
        ids = self.tokenizer(responses, add_special_tokens=False)["input_ids"]
        return [
            r if len(i) <= limit else str(self.tokenizer.decode(i[:limit]))
            for r, i in zip(responses, ids, strict=True)
        ]

    def tokenize(self, prompts: list[str], responses: list[str]) -> dict[str, Tensor]:
        responses = self.cap(responses)
        out = self.tokenizer(
            prompts, responses, truncation="only_first", max_length=self.max_len,
            padding=True, return_tensors="pt",
        )  # fmt: skip
        return {k: v for k, v in out.items() if k in ("input_ids", "attention_mask")}

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        hidden: Tensor = self.model(**batch).last_hidden_state
        return mean_pool(hidden, batch["attention_mask"])

    def freeze(self, trainable_last_layers: int = 0) -> None:
        """Freeze everything, then unfreeze the last N transformer layers."""
        for p in self.model.parameters():
            p.requires_grad = False
        if trainable_last_layers:
            for layer in self.model.encoder.layer[-trainable_last_layers:]:
                for p in layer.parameters():
                    p.requires_grad = True


@torch.no_grad()
def embed(
    encoder: Encoder, prompts: list[str], responses: list[str], device: str, batch_size: int = 64
) -> Tensor:
    """Embed many pairs without gradients, in batches. Returns a CPU tensor (N, dim)."""
    chunks = []
    for i in range(0, len(prompts), batch_size):
        batch = encoder.tokenize(prompts[i : i + batch_size], responses[i : i + batch_size])
        chunks.append(encoder({k: v.to(device) for k, v in batch.items()}).float().cpu())
    return torch.cat(chunks) if chunks else torch.empty(0, encoder.dim)
