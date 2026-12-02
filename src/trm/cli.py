"""`trm`: data → baselines → run (train + test + probes) → report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from trm import __version__, baselines, data, report
from trm.train import TrainConfig

app = typer.Typer(help="A Bradley-Terry reward model in plain PyTorch.", no_args_is_help=True)
DATA, RESULTS, ASSETS = Path("data"), Path("results"), Path("assets")
CACHE, PAIRS = DATA / "cache", DATA / "pairs"


def _splits(limit_train: int | None = None) -> dict[str, list[data.Pair]]:
    return {
        "train": data.read(PAIRS / "train.jsonl", limit_train),
        "dev": data.read(PAIRS / "dev.jsonl"),
        "test": data.read(PAIRS / "test.jsonl"),
    }


@app.callback(invoke_without_command=True)
def _main(version: Annotated[bool, typer.Option("--version")] = False) -> None:
    if version:
        typer.echo(f"tiny-reward-model {__version__}")
        raise typer.Exit


@app.command("data")
def data_cmd() -> None:
    """Download HH-RLHF helpful-base once and write train/dev/test pairs."""
    splits = data.build_splits(data.download(CACHE))
    for name, pairs in splits.items():
        typer.echo(f"{name}: {data.write(PAIRS / f'{name}.jsonl', pairs):,} pairs")


@app.command("baselines")
def baselines_cmd() -> None:
    """Accuracy of the no-learning scorers on dev and test."""
    out: dict[str, dict[str, float]] = {}
    for split in ("dev", "test"):
        pairs = data.read(PAIRS / f"{split}.jsonl")
        out[split] = {
            n: round(baselines.accuracy(pairs, make()), 4)
            for n, make in baselines.BASELINES.items()
        }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "baselines.json").write_text(json.dumps(out, indent=2) + "\n")
    typer.echo(json.dumps(out, indent=2))


@app.command("run")
def run_cmd(
    name: str,
    layers: Annotated[int, typer.Option(help="Encoder layers to unfreeze (0 = head only).")] = 0,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    encoder_lr: float = 2e-5,
    limit_train: Annotated[
        int | None, typer.Option(help="Use only the first N train pairs.")
    ] = None,
    seed: int = 0,
) -> None:
    """Train, choose the best dev epoch, then measure on test and run the probes."""
    from trm.experiment import run  # noqa: PLC0415 (torch import is slow)

    cfg = TrainConfig(lr=lr, encoder_lr=encoder_lr, epochs=epochs, batch_size=batch_size, seed=seed)
    res = run(name, _splits(limit_train), cfg, layers=layers, cache=CACHE, out=RESULTS)
    typer.echo(
        json.dumps(
            {"test": res["test"], "probes": res["probes"], "seconds": res["seconds"]}, indent=2
        )
    )


@app.command("report")
def report_cmd(readme: Annotated[Path | None, typer.Option()] = None) -> None:
    """summary.json, charts and the README headline."""
    summary = report.write_summary(RESULTS)
    for p in report.charts(summary, ASSETS):
        typer.echo(f"chart → {p}")
    line = report.headline(summary)
    if readme and not report.update_readme(readme, line):
        typer.echo(f"no headline markers in {readme}")
    if readme:
        report.update_readme(readme, report.results_table(summary), "results")
    typer.echo(line)
