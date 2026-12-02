"""Human preference pairs: download once, parse, split by conversation.

Source: Anthropic HH-RLHF, `helpful-base` (MIT licence). Each record holds two full
transcripts, `chosen` and `rejected`, that share every turn except the last assistant reply.
We keep that shared prefix as the prompt and the two final replies as the responses.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path

from pydantic import BaseModel, ConfigDict

BASE_URL = "https://huggingface.co/datasets/Anthropic/hh-rlhf/resolve/main/helpful-base"
GZIP_MAGIC = b"\x1f\x8b"
FILES = {"train": "train.jsonl.gz", "test": "test.jsonl.gz"}
ASSISTANT = "\n\nAssistant:"


class Pair(BaseModel):
    model_config = ConfigDict(frozen=True)

    pair_id: str
    prompt: str
    chosen: str
    rejected: str


def download(cache: Path) -> dict[str, Path]:
    """Fetch the raw files into `cache` unless they are already there."""
    cache.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split, name in FILES.items():
        path = cache / name
        if not path.exists():
            urllib.request.urlretrieve(f"{BASE_URL}/{name}", path)
        with path.open("rb") as f:
            if f.read(2) != GZIP_MAGIC:  # e.g. a Git LFS pointer instead of the data
                path.unlink()
                raise ValueError(f"{name}: download is not gzip data")
        paths[split] = path
    return paths


def split_last_turn(transcript: str) -> tuple[str, str]:
    """(everything up to and including the last 'Assistant:', the final reply)."""
    cut = transcript.rfind(ASSISTANT)
    if cut < 0:
        raise ValueError("no assistant turn")
    head = cut + len(ASSISTANT)
    return transcript[:head].strip(), transcript[head:].strip()


def to_pair(record: dict[str, str]) -> Pair | None:
    """A clean pair, or None when the record is unusable (different prompts, empty, identical)."""
    try:
        p_c, chosen = split_last_turn(record["chosen"])
        p_r, rejected = split_last_turn(record["rejected"])
    except (KeyError, ValueError):
        return None
    if p_c != p_r or not chosen or not rejected or chosen == rejected:
        return None
    pid = hashlib.sha1(f"{p_c}\x00{chosen}\x00{rejected}".encode()).hexdigest()[:12]
    return Pair(pair_id=pid, prompt=p_c, chosen=chosen, rejected=rejected)


def read_raw(path: Path) -> Iterator[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def dedupe(pairs: Iterable[Pair]) -> list[Pair]:
    seen: set[str] = set()
    out = []
    for p in pairs:
        if p.pair_id not in seen:
            seen.add(p.pair_id)
            out.append(p)
    return out


def is_dev(prompt: str, share: int = 10) -> bool:
    """Stable 1-in-`share` assignment by prompt, so one conversation never sits in two splits."""
    return int(hashlib.sha1(prompt.encode()).hexdigest(), 16) % share == 0


def build_splits(raw: dict[str, Path]) -> dict[str, list[Pair]]:
    train_all = dedupe(p for r in read_raw(raw["train"]) if (p := to_pair(r)))
    test = dedupe(p for r in read_raw(raw["test"]) if (p := to_pair(r)))
    test_prompts = {p.prompt for p in test}
    train_all = [p for p in train_all if p.prompt not in test_prompts]  # no prompt in two splits
    return {
        "train": [p for p in train_all if not is_dev(p.prompt)],
        "dev": [p for p in train_all if is_dev(p.prompt)],
        "test": test,
    }


def write(path: Path, pairs: Iterable[Pair]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(p.model_dump_json() + "\n")
            n += 1
    return n


def read(path: Path, limit: int | None = None) -> list[Pair]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            out.append(Pair.model_validate_json(line))
            if limit is not None and len(out) >= limit:
                break
    return out
