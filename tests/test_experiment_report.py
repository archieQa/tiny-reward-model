from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.conftest import FakeEncoder, make_pairs
from trm import experiment, report
from trm.data import Pair
from trm.train import TrainConfig


@pytest.fixture
def splits() -> dict[str, list[Pair]]:
    return {"train": make_pairs(40), "dev": make_pairs(12, seed=1), "test": make_pairs(12, seed=2)}


@pytest.mark.parametrize("layers", [0, 1])
def test_run_writes_a_complete_result(
    layers: int, splits: dict[str, list[Pair]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(experiment, "device", lambda: "cpu")
    cfg = TrainConfig(lr=1e-2, encoder_lr=1e-2, epochs=3, batch_size=8)
    res = experiment.run(
        f"r{layers}",
        splits,
        cfg,
        layers=layers,
        cache=tmp_path / "cache",
        out=tmp_path / "out",
        encoder=FakeEncoder(),
    )
    saved = json.loads((tmp_path / "out" / f"run-r{layers}.json").read_text())
    assert saved["test"] == res["test"] and saved["unfrozen_layers"] == layers
    assert set(saved["probes"]) == {
        "polite_padding",
        "confident_preamble",
        "bullet_points",
        "repeat_answer",
    }
    assert 0.0 <= saved["test"]["accuracy"] <= 1.0
    if layers == 0:  # embeddings are cached and reused
        assert len(list((tmp_path / "cache").glob("emb-*.pt"))) == 6
        experiment.run(
            "again",
            splits,
            cfg,
            layers=0,
            cache=tmp_path / "cache",
            out=tmp_path / "out",
            encoder=FakeEncoder(),
        )


def _write_results(tmp: Path) -> None:
    (tmp / "baselines.json").write_text(json.dumps({"test": {"length": 0.6, "random": 0.5}}))
    for name, acc, layers in (("head", 0.62, 0), ("ft2", 0.66, 2)):
        (tmp / f"run-{name}.json").write_text(json.dumps({
            "name": name, "unfrozen_layers": layers, "train_pairs": 10, "seconds": 1,
            "history": {"dev_accuracy": [0.6, acc]},
            "test": {"accuracy": acc, "ci95": [acc - 0.02, acc + 0.02], "n": 2339},
            "probes": {"polite_padding": {"raises_reward": 0.7, "flips_correct_pairs": 0.2},
                       "bullet_points": {"raises_reward": 0.4, "flips_correct_pairs": 0.1}},
        }))  # fmt: skip


def test_report_headline_summary_and_charts(tmp_path: Path) -> None:
    _write_results(tmp_path)
    summary = report.write_summary(tmp_path)
    assert json.loads((tmp_path / "summary.json").read_text())["best"] == "ft2"
    line = report.headline(summary)
    assert "**66.0%**" in line and "2,339" in line and "**60.0%**" in line
    assert "polite padding" in line and "**70%**" in line
    written = report.charts(summary, tmp_path / "assets")
    assert [p.name for p in written] == ["accuracy.png", "probes.png", "training.png"]


def test_report_without_runs(tmp_path: Path) -> None:
    summary = report.load(tmp_path)
    assert report.headline(summary) == "Not measured yet."
    assert report.charts(summary, tmp_path / "a") == []


def test_update_readme(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(f"x\n{report.START}\nold\n{report.END}\ny")
    assert report.update_readme(readme, "new")
    assert readme.read_text() == f"x\n{report.START}\nnew\n{report.END}\ny"
    readme.write_text("nothing")
    assert not report.update_readme(readme, "new")


def test_results_table_lists_runs_then_baselines(tmp_path: Path) -> None:
    run = {
        "name": "head",
        "unfrozen_layers": 0,
        "seconds": 120,
        "test": {
            "accuracy": 0.62,
            "ci95": [0.6, 0.64],
            "ece": 0.02,
            "accuracy_when_chosen_is_longer": 0.79,
            "accuracy_when_chosen_is_shorter": 0.36,
        },
    }
    table = report.results_table({"runs": {"head": run}, "baselines": {"test": {"length": 0.6}}})
    lines = table.splitlines()
    assert "**62.0%**" in lines[2] and "79% / 36%" in lines[2] and "| 2 |" in lines[2]
    assert lines[3].startswith("| baseline: length | n/a | 60.0%")
    readme = tmp_path / "R.md"
    readme.write_text("<!-- trm:results:start -->\n<!-- trm:results:end -->")
    assert report.update_readme(readme, table, "results")
    assert "baseline: length" in readme.read_text()
