from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from trm import data

T = "\n\nHuman: hi\n\nAssistant: hello\n\nHuman: help me\n\nAssistant:"


def record(chosen: str, rejected: str, prefix: str = T) -> dict[str, str]:
    return {"chosen": f"{prefix} {chosen}", "rejected": f"{prefix} {rejected}"}


def test_split_last_turn_keeps_history_as_prompt() -> None:
    prompt, reply = data.split_last_turn(T + " Sure, here you go.")
    assert prompt.endswith("help me\n\nAssistant:")
    assert reply == "Sure, here you go."
    with pytest.raises(ValueError, match="no assistant"):
        data.split_last_turn("Human: only a question")


@pytest.mark.parametrize(
    ("rec", "ok"),
    [
        (record("good", "bad"), True),
        (record("same", "same"), False),  # identical answers carry no preference
        (record("", "bad"), False),
        (
            {"chosen": T + " a", "rejected": "\n\nHuman: other\n\nAssistant: b"},
            False,
        ),  # prompts differ
        ({"chosen": "no assistant here"}, False),
    ],
)
def test_to_pair_filters_unusable_records(rec: dict[str, str], ok: bool) -> None:
    assert (data.to_pair(rec) is not None) is ok


def test_pair_ids_are_stable_and_dedupe_works() -> None:
    a, b = data.to_pair(record("x", "y")), data.to_pair(record("x", "y"))
    assert a and b and a.pair_id == b.pair_id
    assert len(data.dedupe([a, b])) == 1


def test_dev_assignment_is_by_prompt_and_stable() -> None:
    assert data.is_dev("p") == data.is_dev("p")
    share = sum(data.is_dev(f"prompt {i}") for i in range(5000)) / 5000
    assert 0.07 < share < 0.13


def _gz(path: Path, rows: list[dict[str, str]]) -> Path:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return path


def test_build_splits_never_shares_a_prompt(tmp_path: Path) -> None:
    train = [
        record(f"good {i}", f"bad {i}", prefix=f"\n\nHuman: q{i}\n\nAssistant:") for i in range(300)
    ]
    test = [record("g", "b", prefix="\n\nHuman: q7\n\nAssistant:")]  # q7 also appears in train
    raw = {
        "train": _gz(tmp_path / "train.jsonl.gz", train),
        "test": _gz(tmp_path / "test.jsonl.gz", test),
    }
    splits = data.build_splits(raw)
    prompts = {s: {p.prompt for p in ps} for s, ps in splits.items()}
    assert not prompts["train"] & prompts["test"]
    assert not prompts["train"] & prompts["dev"]
    assert not prompts["dev"] & prompts["test"]
    assert len(splits["test"]) == 1 and splits["dev"]


def test_write_and_read_round_trip(tmp_path: Path) -> None:
    pairs = [p for i in range(5) if (p := data.to_pair(record(f"a{i}", f"b{i}")))]
    path = tmp_path / "x" / "pairs.jsonl"
    assert data.write(path, pairs) == 5
    assert data.read(path) == pairs
    assert data.read(path, limit=2) == pairs[:2]


def test_download_uses_cache_and_rejects_non_gzip(tmp_path: Path) -> None:
    for name in data.FILES.values():
        _gz(tmp_path / name, [record("a", "b")])
    assert set(data.download(tmp_path)) == {"train", "test"}  # cached: no network
    (tmp_path / "test.jsonl.gz").write_text("version https://git-lfs.github.com/spec/v1")
    with pytest.raises(ValueError, match="not gzip"):
        data.download(tmp_path)
    assert not (tmp_path / "test.jsonl.gz").exists()  # a bad file is never kept
