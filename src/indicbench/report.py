"""Write measured results into the report, between AUTO markers.

Prose is written by hand. Every table comes from a run directory, so numbers cannot be
mistyped, and `indicbench report` refreshes them after a new run.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pandas as pd
import yaml

from .analysis import analyze
from .render import LANGUAGES
from .tasks import get_task
from .viz import make_figures


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def _points(x: float) -> str:
    return f"{100 * x:+.1f}"


def _p(x: float) -> str:
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def _markdown(rows: list[dict]) -> str:
    if not rows:
        return "_No data._"
    head = list(rows[0])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(r[h]) for h in head) + " |" for r in rows]
    return "\n".join(lines)


def _accuracy(table: pd.DataFrame, extra: str | None = None) -> str:
    keys = ["model"] + ([extra] if extra else [])
    rows = []
    for key, group in table.groupby(keys, sort=False):
        row = dict(zip([k.capitalize() for k in keys], key))
        if extra == "task":
            row["Task"] = get_task(row["Task"]).title
        row["n per language"] = "/".join(dict.fromkeys(str(n) for n in group.n))
        for r in group.set_index("lang").reindex(LANGUAGES).dropna(subset=["n"]).itertuples():
            row[f"{LANGUAGES[r.Index]} % [95% CI]"] = (
                f"{_pct(r.accuracy)} [{_pct(r.ci_low)}, {_pct(r.ci_high)}]"
            )
        rows.append(row)
    return _markdown(rows)


def _gaps(table: pd.DataFrame, extra: str | None = None) -> str:
    rows = []
    for r in table.itertuples():
        row = {"Model": r.model}
        if extra:
            value = getattr(r, extra)
            row[extra.capitalize()] = get_task(value).title if extra == "task" else value
        rows.append(
            row
            | {
                "Language": LANGUAGES[r.lang],
                "Pairs": r.n_pairs,
                "Gap, points [95% CI]": (
                    f"{_points(r.gap)} [{_points(r.ci_low)}, {_points(r.ci_high)}]"
                ),
                "Only English right": r.only_en_correct,
                "Only this language right": r.only_lang_correct,
                "p": _p(r.p),
                "p (Holm)": _p(r.p_holm),
            }
        )
    return _markdown(rows)


def _outputs(table: pd.DataFrame) -> str:
    return _markdown(
        [
            {
                "Model": r.model,
                "Language": LANGUAGES[r.lang],
                "Partial credit %": _pct(r.partial_credit),
                "Unparsed %": _pct(r.unparsed_rate),
                "Truncated %": _pct(r.truncated_rate),
                "Prompt tokens": f"{r.mean_prompt_tokens:.0f}",
                "Output tokens": f"{r.mean_output_tokens:.0f}",
            }
            for r in table.itertuples()
        ]
    )


def _smd(table: pd.DataFrame) -> str:
    if table.empty:
        return "_Not computed: no task was tested at four or more complexity levels._"
    return _markdown(
        [
            {
                "Model": r.model,
                "Task": get_task(r.task).title,
                "Language": LANGUAGES[r.lang],
                "SMD ± SD, points": f"{_points(r.smd)} ± {_pct(r.smd_sd)}",
                "Permutation p": _p(r.smd_p),
                "At complexity": f"{r.at_complexity:.1f}",
                "Fit R² (English / language)": f"{r.r2_en:.2f} / {r.r2_other:.2f}",
            }
            for r in table.itertuples()
        ]
    )


def _provenance(run_dir: Path, scores: pd.DataFrame) -> str:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    data, env = manifest["dataset"], manifest["environment"]
    expected = data["n_prompts"] * len(manifest["models"])
    errors = int((scores.outcome == "error").sum())
    hours = sum(s["seconds"] for s in manifest["sessions"]) / 3600
    lines = [
        f"- Run: `{run_dir.name}`, started {manifest['started']}",
        f"- Prompts answered: {len(scores) - errors} of {expected} ({errors} request errors)",
        f"- Dataset: `{data['spec']['name']}`, seed {data['spec']['seed']}, {data['n_items']} "
        f"items, SHA-256 `{data['items_sha256'][:16]}…`",
        f"- Prompt mode: `{data['spec']['mode']}`; instruction language: "
        f"`{data['spec']['instruction_lang']}`",
        f"- Software: IndicBench {env['indicbench']}, Python {env['python']}, {env['platform']}",
        f"- Total inference time: {hours:.2f} h",
    ]
    for name, info in manifest["models"].items():
        detail = ", ".join(f"{k} {str(v)[:16]}" for k, v in info.items()) or "no fingerprint"
        lines.append(f"- Model `{name}`: {detail}")
    return "\n".join(lines)


def fill_markers(text: str, blocks: dict[str, str]) -> str:
    for name in re.findall(r"<!-- AUTO:(\S+) -->", text):
        if name not in blocks:
            raise ValueError(f"report asks for unknown block {name!r}")
        pattern = rf"(<!-- AUTO:{re.escape(name)} -->).*?(<!-- /AUTO:{re.escape(name)} -->)"
        text, n = re.subn(
            pattern, lambda m: f"{m[1]}\n{blocks[name]}\n{m[2]}", text, flags=re.DOTALL
        )
        if n != 1:
            raise ValueError(f"block {name!r} must appear once and be closed")
    return text


def update_report(run_dir: Path, report: Path) -> None:
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    if any(m["provider"] == "simulated" for m in config["models"]):
        raise ValueError("this run contains simulated models; they must not enter the report")
    tables = analyze(run_dir)
    figures = make_figures(tables, run_dir / "figures")
    (report.parent / "figures").mkdir(parents=True, exist_ok=True)
    for figure in figures:
        shutil.copy(figure, report.parent / "figures" / figure.name)
    blocks = {
        "provenance": _provenance(run_dir, tables["scores"]),
        "accuracy_overall": _accuracy(tables["accuracy_overall"]),
        "accuracy_by_task": _accuracy(tables["accuracy_by_task"], "task"),
        "accuracy_by_difficulty": _accuracy(tables["accuracy_by_difficulty"], "difficulty"),
        "gap_overall": _gaps(tables["gap_overall"]),
        "gap_by_task": _gaps(tables["gap_by_task"], "task"),
        "gap_by_difficulty": _gaps(tables["gap_by_difficulty"], "difficulty"),
        "outputs": _outputs(tables["accuracy_overall"]),
        "smd": _smd(tables["smd"]),
    }
    text = fill_markers(report.read_text(encoding="utf-8"), blocks)
    report.write_text(text, encoding="utf-8", newline="\n")
