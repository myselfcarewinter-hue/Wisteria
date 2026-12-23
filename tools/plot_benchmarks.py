"""Draw the charts of docs/benchmark-report.md from docs/benchmarks.json (needs matplotlib)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

DOCS = Path(__file__).resolve().parent.parent / "docs"
DATA = json.loads((DOCS / "benchmarks.json").read_text(encoding="utf-8"))
OURS, THEIRS = "#257de0", "#f47230"   # colorblind-safe pair; the color always means the same engine
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                     "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": INK, "savefig.dpi": 160})


def bar(ax, y: float, value: float, height: float, color: str, xmax: float) -> None:
    """Horizontal bar with a square start and a 4px-rounded end, value at the tip."""
    box = ax.get_window_extent()
    rx, y0, y1 = 4 * xmax / box.width, y - height / 2, y + height / 2
    ry = 4 * abs(ax.get_ylim()[1] - ax.get_ylim()[0]) / box.height
    M, L, Q, Z = MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CLOSEPOLY
    pts = [(0, y0), (value - rx, y0), (value, y0), (value, y0 + ry), (value, y1 - ry), (value, y1), (value - rx, y1),
           (0, y1), (0, y0)]
    ax.add_patch(PathPatch(MPath(pts, [M, L, Q, Q, L, Q, Q, L, Z]), facecolor=color, linewidth=0))
    ax.text(value + xmax * 0.012, y, f"{value:,.0f}", va="center", fontsize=10, color=INK)


def style(ax, labels: list[str], xmax: float, title: str) -> None:
    ax.set_xlim(0, xmax)
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.set_yticks(range(len(labels)), labels)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5, integer=True))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, color=MUTED)


def heading(fig, title: str, subtitle: str) -> None:
    fig.text(0.012, 0.965, title, fontsize=15, fontweight="semibold", va="top")
    fig.text(0.012, 0.965 - 0.36 / fig.get_figheight(), subtitle, fontsize=10.5, color=MUTED, va="top")


def ladder() -> None:
    rows = DATA["ladder_q8_0"]
    labels = [f"{r['step']}, {r['threads']} thread{'s' if r['threads'] > 1 else ''}" for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), sharey=True)
    fig.subplots_adjust(left=0.165, right=0.975, top=0.72, bottom=0.1, wspace=0.08)
    for ax, key, title in zip(axes, ("generation", "prompt"), ("Generation, tokens per second", "Prompt, tokens per second")):
        xmax = max(r[key] for r in rows) * 1.14
        style(ax, labels, xmax, title)
        for i, r in enumerate(rows):
            bar(ax, i, r[key], 0.5, OURS, xmax)
    heading(fig, "SIMD and threads made generation 5x and prompts 11x faster", f"{DATA['model']} Q8_0 on {DATA['machine']}")
    fig.savefig(DOCS / "images" / "ladder.png")


def versus() -> None:
    rows = [r for r in DATA["vs_llamacpp"] if r["threads"] == 8 and r["model"] == DATA["model"]]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.975, top=0.66, bottom=0.09, wspace=0.08)
    for ax, key, title in zip(axes, ("generation", "prompt"), ("Generation, tokens per second", "Prompt, tokens per second")):
        xmax = max(max(r[key]) for r in rows) * 1.14
        style(ax, [r["type"] for r in rows], xmax, title)
        for i, r in enumerate(rows):
            for k, color in enumerate((OURS, THEIRS)):
                bar(ax, i + (k - 0.5) * 0.36, r[key][k], 0.33, color, xmax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (OURS, THEIRS)]
    fig.legend(handles, ["Wisteria", "llama.cpp"], loc="upper left", bbox_to_anchor=(0.004, 0.835), ncols=2,
               frameon=False, handlelength=1, handleheight=1, columnspacing=1.4)
    heading(fig, "Ahead of llama.cpp on quantized prompts, close at generating",
            f"{DATA['model']}, 8 threads, same model files, on {DATA['machine']}, plugged in")
    fig.savefig(DOCS / "images" / "vs-llamacpp.png")


if __name__ == "__main__":
    ladder()
    versus()
