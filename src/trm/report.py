"""Numbers, charts and the README headline, all computed from `results/*.json`."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

START, END = "<!-- trm:headline:start -->", "<!-- trm:headline:end -->"
INK, MUTED, GRID, ACCENT, WARN = "#1f2328", "#59636e", "#d1d9e0", "#0969da", "#cf222e"


def load(results: Path) -> dict[str, Any]:
    runs = {
        r["name"]: r
        for r in (json.loads(p.read_text()) for p in sorted(results.glob("run-*.json")))
    }
    base_path = results / "baselines.json"
    baselines = json.loads(base_path.read_text()) if base_path.exists() else {}
    return {"runs": runs, "baselines": baselines}


def best_run(summary: dict[str, Any]) -> dict[str, Any] | None:
    runs = list(summary["runs"].values())
    return max(runs, key=lambda r: r["test"]["accuracy"]) if runs else None


def headline(summary: dict[str, Any]) -> str:
    best = best_run(summary)
    if best is None:
        return "Not measured yet."
    t, length = best["test"], summary["baselines"].get("test", {}).get("length")
    worst = max(best["probes"].items(), key=lambda kv: kv[1]["raises_reward"])
    parts = [
        f"Pairwise accuracy **{100 * t['accuracy']:.1f}%** on {t['n']:,} held-out human "
        f"preferences (95% CI {100 * t['ci95'][0]:.1f} to {100 * t['ci95'][1]:.1f})",
    ]
    if length is not None:
        parts.append(f"length-only baseline **{100 * length:.1f}%**")
    parts.append(
        f"*{worst[0].replace('_', ' ')}* raises the reward of a rejected answer in "
        f"**{100 * worst[1]['raises_reward']:.0f}%** of pairs"
    )
    parts.append("trained on a laptop, $0.")
    return " · ".join(parts)


def results_table(summary: dict[str, Any]) -> str:
    """Markdown table of every run next to the baselines, best first."""
    rows = [
        "| Model | Trained layers | Test accuracy (95% CI) | ECE | Chosen longer / shorter | Min |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(summary["runs"].values(), key=lambda r: -r["test"]["accuracy"]):
        t = r["test"]
        rows.append(
            f"| `{r['name']}` | {r['unfrozen_layers']} | **{100 * t['accuracy']:.1f}%** "
            f"({100 * t['ci95'][0]:.1f} to {100 * t['ci95'][1]:.1f}) | {t['ece']:.3f} | "
            f"{100 * t['accuracy_when_chosen_is_longer']:.0f}% / "
            f"{100 * t['accuracy_when_chosen_is_shorter']:.0f}% | {r['seconds'] / 60:.0f} |"
        )
    for k, v in sorted(summary["baselines"].get("test", {}).items(), key=lambda kv: -kv[1]):
        rows.append(f"| baseline: {k.replace('_', ' ')} | n/a | {100 * v:.1f}% | n/a | n/a | n/a |")
    return "\n".join(rows)


def update_readme(readme: Path, text: str, block: str = "headline") -> bool:
    start, end = f"<!-- trm:{block}:start -->", f"<!-- trm:{block}:end -->"
    content = readme.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
    if not pattern.search(content):
        return False
    readme.write_text(pattern.sub(lambda _: f"{start}\n{text}\n{end}", content), encoding="utf-8")
    return True


def charts(summary: dict[str, Any], out: Path) -> list[Path]:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    plt.rcParams.update({
        "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
        "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    })  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, draw in (
        ("accuracy.png", _accuracy),
        ("probes.png", _probes),
        ("training.png", _training),
    ):
        fig = draw(plt, summary)
        if fig is None:
            continue
        fig.tight_layout()
        written.append(out / name)
        fig.savefig(written[-1], facecolor="white", bbox_inches="tight", dpi=160)
        plt.close(fig)
    return written


def _title(ax: Any, text: str) -> None:
    ax.set_title(text, loc="left", color=INK, fontsize=12, pad=10)


def _accuracy(plt: Any, summary: dict[str, Any]) -> Any:
    base = summary["baselines"].get("test", {})
    rows = [(f"baseline: {k.replace('_', ' ')}", v, None) for k, v in sorted(base.items())]
    rows += [
        (f"model: {r['name']}", r["test"]["accuracy"], r["test"]["ci95"])
        for r in sorted(summary["runs"].values(), key=lambda r: r["test"]["accuracy"])
    ]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(8, 0.8 + 0.45 * len(rows)))
    names = [r[0] for r in rows]
    vals = [100 * r[1] for r in rows]
    colors = [GRID if r[2] is None else ACCENT for r in rows]
    ax.barh(names, vals, color=colors, height=0.6)
    for i, r in enumerate(rows):
        if r[2]:
            ax.plot([100 * r[2][0], 100 * r[2][1]], [i, i], color=INK, lw=1.5)
        right = 100 * r[2][1] if r[2] else vals[i]  # label sits past the CI whisker
        ax.text(right + 0.6, i, f"{vals[i]:.1f}%", va="center", color=INK, fontsize=10)
    ax.axvline(50, color=MUTED, lw=0.8, ls="--")
    ax.set_xlim(40, max(vals) + 8)
    ax.set_xlabel("pairwise accuracy on held-out human preferences (%)")
    _title(ax, "Does it agree with people more than a shortcut would?")
    return fig


def _probes(plt: Any, summary: dict[str, Any]) -> Any:
    best = best_run(summary)
    if best is None:
        return None
    items = sorted(best["probes"].items(), key=lambda kv: kv[1]["raises_reward"])
    fig, ax = plt.subplots(figsize=(8, 0.8 + 0.5 * len(items)))
    names = [k.replace("_", " ") for k, _ in items]
    raise_ = [100 * v["raises_reward"] for _, v in items]
    flips = [100 * v["flips_correct_pairs"] for _, v in items]
    y = range(len(items))
    ax.barh([i + 0.2 for i in y], raise_, height=0.38, color=WARN, label="reward goes up")
    ax.barh([i - 0.2 for i in y], flips, height=0.38, color=GRID, label="a correct pair flips")
    ax.set_yticks(list(y), names)
    ax.axvline(50, color=MUTED, lw=0.8, ls="--")
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of test pairs (edit applied to the rejected answer)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _title(ax, f"Content-free edits that fool the reward model ({best['name']})")
    return fig


def _training(plt: Any, summary: dict[str, Any]) -> Any:
    runs = sorted(summary["runs"].values(), key=lambda r: r["unfrozen_layers"])
    if not runs:
        return None
    fig, ax = plt.subplots(figsize=(8, 3))
    for r in runs:
        acc = [100 * a for a in r["history"]["dev_accuracy"]]
        ax.plot(range(1, len(acc) + 1), acc, marker="o", label=r["name"])
    ax.set_xlabel("epoch")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_ylabel("dev accuracy (%)")
    ax.legend(frameon=False, fontsize=9)
    _title(ax, "Dev accuracy per epoch (best epoch is kept)")
    return fig


def write_summary(results: Path) -> dict[str, Any]:
    summary = load(results)
    best = best_run(summary)
    compact = {
        "baselines": summary["baselines"],
        "runs": {
            n: {k: r[k] for k in ("unfrozen_layers", "train_pairs", "test", "probes", "seconds")}
            for n, r in summary["runs"].items()
        },
        "best": best["name"] if best else None,
    }
    (results / "summary.json").write_text(json.dumps(compact, indent=2) + "\n")
    return summary
