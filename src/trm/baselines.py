"""Scorers with no learning at all. A reward model is only interesting if it beats these."""

from __future__ import annotations

import random
import re
from collections.abc import Callable

from trm.data import Pair

Scorer = Callable[[str, str], float]  # (prompt, response) -> reward
WORD = re.compile(r"[a-z']+")


def length(prompt: str, response: str) -> float:
    return float(len(response))


def prompt_overlap(prompt: str, response: str) -> float:
    """Share of the response's words that also appear in the prompt (stays on topic)."""
    words = WORD.findall(response.lower())
    if not words:
        return 0.0
    vocab = set(WORD.findall(prompt.lower()))
    return sum(w in vocab for w in words) / len(words)


def random_scorer(seed: int = 0) -> Scorer:
    rng = random.Random(seed)
    return lambda prompt, response: rng.random()


def accuracy(pairs: list[Pair], score: Scorer) -> float:
    """Share of pairs where the chosen response scores strictly higher; ties count half."""
    total = 0.0
    for p in pairs:
        c, r = score(p.prompt, p.chosen), score(p.prompt, p.rejected)
        total += 1.0 if c > r else 0.5 if c == r else 0.0
    return total / len(pairs) if pairs else 0.0


BASELINES: dict[str, Callable[[], Scorer]] = {
    "random": random_scorer,
    "length": lambda: length,
    "prompt_overlap": lambda: prompt_overlap,
}
