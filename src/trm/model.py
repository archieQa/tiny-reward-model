"""The reward model: an encoder, then a small MLP that maps the vector to one number."""

from __future__ import annotations

from torch import Tensor, nn

from trm.encoder import Encoder


class RewardHead(nn.Module):
    def __init__(self, dim: int, hidden: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.net(x)
        return out.squeeze(-1)


class RewardModel(nn.Module):
    """Encoder + head, for fine-tuning end to end. Input: a tokenized batch. Output: (B,)."""

    def __init__(self, encoder: Encoder, head: RewardHead) -> None:
        super().__init__()
        assert isinstance(encoder, nn.Module)
        self.encoder = encoder
        self.head = head

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        reward: Tensor = self.head(self.encoder(batch))
        return reward
