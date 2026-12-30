"""Static figures for the report. A language keeps its colour and marker everywhere."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .render import LANGUAGES  # noqa: E402
from .tasks import get_task  # noqa: E402

COLORS = {"en": "#257de0", "hi": "#f47230", "bn": "#00b894"}
MARKERS = {"en": "o", "hi": "s", "bn": "^"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
STYLE = {
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": AXIS,
    "axes.titlesize": 9,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "savefig.dpi": 180,
    "savefig.bbox": "tight",
}


def _langs(table: pd.DataFrame) -> list[str]:
    return [lang for lang in LANGUAGES if lang in set(table.lang)]


def accuracy_curves(cells: pd.DataFrame, path: Path) -> None:
    models, tasks = list(cells.model.unique()), list(cells.task.unique())
    fig, axes = plt.subplots(
        len(models),
        len(tasks),
        figsize=(2.5 * len(tasks) + 0.6, 2.2 * len(models) + 0.7),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for row, model in zip(axes, models):
        for ax, task in zip(row, tasks):
            part = cells[(cells.model == model) & (cells.task == task)]
            levels = sorted(part.complexity.unique())
            offsets = np.linspace(-0.08, 0.08, len(_langs(cells)))
            for lang, offset in zip(_langs(cells), offsets):
                line = part[part.lang == lang].sort_values("complexity")
                x = np.array([levels.index(c) for c in line.complexity]) + offset
                ax.vlines(x, line.ci_low, line.ci_high, color=COLORS[lang], lw=1, alpha=0.6)
                ax.plot(
                    x,
                    line.accuracy,
                    color=COLORS[lang],
                    marker=MARKERS[lang],
                    ms=5.5,
                    mec="white",
                    mew=0.8,
                    lw=1.8,
                    label=LANGUAGES[lang],
                )
            ax.set_xticks(range(len(levels)), levels)
            ax.set_xlim(-0.3, len(levels) - 0.7)
            ax.set_ylim(-0.03, 1.03)
            ax.grid(axis="y")
            if ax in axes[0]:
                ax.set_title(get_task(task).title)
            if ax in axes[-1]:
                ax.set_xlabel(get_task(task).complexity_measure.split(" (")[0])
        row[0].set_ylabel(f"{model}\naccuracy")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=len(labels))
    fig.savefig(path)
    plt.close(fig)


def gap_forest(gaps: pd.DataFrame, overall: pd.DataFrame, path: Path) -> None:
    """Paired gap per task, with the pooled gap for each model at the bottom."""
    models = list(gaps.model.unique())
    langs = [lang for lang in LANGUAGES if lang in set(gaps.lang)]
    rows = [*gaps.task.unique(), "all"]
    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(3.6 * len(models) + 1, 0.55 * len(rows) + 1.2),
        sharey=True,
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    both = pd.concat([gaps, overall.assign(task="all")])
    for ax, model in zip(axes[0], models):
        for y, task in enumerate(rows):
            for lang, offset in zip(langs, np.linspace(-0.16, 0.16, len(langs))):
                hit = both[(both.model == model) & (both.task == task) & (both.lang == lang)]
                if hit.empty:
                    continue
                r = hit.iloc[0]
                ax.hlines(y + offset, 100 * r.ci_low, 100 * r.ci_high, color=COLORS[lang], lw=1.8)
                ax.plot(
                    100 * r.gap,
                    y + offset,
                    MARKERS[lang],
                    color=COLORS[lang],
                    ms=7,
                    mec="white",
                    mew=0.8,
                    label=LANGUAGES[lang] if y == 0 else None,
                )
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.axhline(len(rows) - 1.5, color=AXIS, lw=0.6)
        ax.set_yticks(range(len(rows)), [get_task(t).title for t in rows[:-1]] + ["All tasks"])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x")
        ax.set_title(model)
        ax.set_xlabel("English minus language (points)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=len(labels))
    fig.savefig(path)
    plt.close(fig)


def difficulty_heatmap(table: pd.DataFrame, path: Path) -> None:
    models, levels = list(table.model.unique()), list(table.difficulty.unique())
    langs = _langs(table)
    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(0.95 * len(levels) * len(models) + 1.6, 0.55 * len(langs) + 1.1),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, model in zip(axes[0], models):
        grid = (
            table[table.model == model]
            .pivot(index="lang", columns="difficulty", values="accuracy")
            .reindex(index=langs, columns=levels)
        )
        ax.pcolormesh(100 * grid.to_numpy(), cmap=BLUES, vmin=0, vmax=100, ec="white", lw=2)
        for i, j in np.ndindex(grid.shape):
            value = grid.iat[i, j]
            if np.isfinite(value):
                ink = "white" if value > 0.5 else INK
                ax.text(
                    j + 0.5, i + 0.5, f"{100 * value:.0f}%", ha="center", va="center", color=ink
                )
        ax.set_xticks(np.arange(len(levels)) + 0.5, levels)
        ax.set_yticks(np.arange(len(langs)) + 0.5, [LANGUAGES[x] for x in langs])
        ax.set_ylim(len(langs), 0)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(model)
    fig.savefig(path)
    plt.close(fig)


def token_cost(overall: pd.DataFrame, path: Path) -> None:
    """Mean prompt length: the same facts cost more tokens in Indic scripts."""
    models, langs = list(overall.model.unique()), _langs(overall)
    fig, ax = plt.subplots(figsize=(4.6, 0.75 * len(models) + 1.1), layout="constrained")
    height = 0.8 / len(langs)
    for i, model in enumerate(models):
        for j, lang in enumerate(langs):
            row = overall[(overall.model == model) & (overall.lang == lang)].iloc[0]
            y = i + (j - (len(langs) - 1) / 2) * height
            label = LANGUAGES[lang] if i == 0 else None
            ax.barh(y, row.mean_prompt_tokens, height * 0.88, color=COLORS[lang], label=label)
            ax.text(
                row.mean_prompt_tokens, y, f" {row.mean_prompt_tokens:.0f}", va="center", fontsize=8
            )
    ax.set_yticks(range(len(models)), models)
    ax.set_ylim(len(models) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.margins(x=0.12)
    ax.grid(axis="x")
    ax.set_xlabel("mean prompt tokens")
    fig.legend(loc="outside upper center", ncols=len(langs))
    fig.savefig(path)
    plt.close(fig)


def make_figures(tables: dict[str, pd.DataFrame], out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        accuracy_curves(tables["accuracy_by_cell"], out / "accuracy_curves.png")
        if not tables["gap_by_task"].empty:
            gap_forest(tables["gap_by_task"], tables["gap_overall"], out / "gap_forest.png")
        difficulty_heatmap(tables["accuracy_by_difficulty"], out / "difficulty_heatmap.png")
        if tables["accuracy_overall"].mean_prompt_tokens.notna().all():
            token_cost(tables["accuracy_overall"], out / "token_cost.png")
    return sorted(out.glob("*.png"))
