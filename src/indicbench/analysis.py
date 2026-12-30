"""Derive scores and metric tables from a run directory."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import load_dataset
from .runner import latest_responses
from .scoring import score_text
from .stats import holm, mcnemar_exact, paired_bootstrap, smd_analysis, wilson

MIN_LEVELS_FOR_CURVE = 4


def score_run(run_dir: Path) -> pd.DataFrame:
    """One row per answered prompt. Request errors are kept, with outcome "error"."""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    items, dataset = load_dataset(Path(manifest["dataset"]["path"]))
    if dataset["items_sha256"] != manifest["dataset"]["items_sha256"]:
        raise ValueError("the dataset on disk is not the one this run used")
    by_id = {item["item_id"]: item for item in items}
    rows = []
    for (model, item_id, lang), r in latest_responses(run_dir).items():
        item = by_id[item_id]
        row = {
            "model": model,
            "lang": lang,
            "task": item["task"],
            "difficulty": item["difficulty"],
            "complexity": item["complexity"],
            "item_id": item_id,
            "truncated": r["finish"] == "length",
            "prompt_tokens": r.get("prompt_tokens"),
            "output_tokens": r.get("output_tokens"),
            "latency_s": r["latency_s"],
        }
        if r["error"]:
            row |= {"outcome": "error", "correct": np.nan, "partial": np.nan}
        else:
            score = score_text(item["task"], r["text"], item["answer"], r["finish"])
            row |= {
                "outcome": score.outcome,
                "correct": float(score.correct),
                "partial": score.partial,
            }
        rows.append(row)
    if not rows:
        raise ValueError(f"{run_dir} has no responses")
    return pd.DataFrame(rows)


def accuracy_table(scores: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, group in scores[scores.outcome != "error"].groupby(by, sort=False):
        hits, n = int(group.correct.sum()), len(group)
        low, high = wilson(hits, n)
        rows.append(
            {
                **dict(zip(by, key)),
                "n": n,
                "accuracy": hits / n,
                "ci_low": low,
                "ci_high": high,
                "partial_credit": group.partial.mean(),
                "unparsed_rate": (group.outcome == "unparsed").mean(),
                "refusal_rate": (group.outcome == "refusal").mean(),
                "truncated_rate": group.truncated.mean(),
                "mean_prompt_tokens": group.prompt_tokens.astype(float).mean(),
                "mean_output_tokens": group.output_tokens.astype(float).mean(),
            }
        )
    return pd.DataFrame(rows)


def _paired(scores: pd.DataFrame, value: str) -> pd.DataFrame:
    """Items as rows, languages as columns."""
    index = ["model", "task", "difficulty", "complexity", "item_id"]
    return scores.pivot(index=index, columns="lang", values=value).reset_index()


def gap_table(scores: pd.DataFrame, by: list[str], reference: str = "en") -> pd.DataFrame:
    """Paired gap (reference minus language), positive when the reference does better.

    Only items answered in both languages count. Holm's correction covers the whole table.
    """
    correct, partial = _paired(scores, "correct"), _paired(scores, "partial")
    rows = []
    for lang in [x for x in scores.lang.unique() if x != reference]:
        for key, group in correct.groupby(by, sort=False):
            group = group.dropna(subset=[reference, lang])
            if group.empty:
                continue
            difference = (group[reference] - group[lang]).to_numpy(float)
            strata = (group.task + "/" + group.complexity.astype(str)).to_numpy()
            low, high = paired_bootstrap(difference, strata)
            only_ref, only_lang, p = mcnemar_exact(group[reference] == 1, group[lang] == 1)
            part = partial.loc[group.index]
            rows.append(
                {
                    **dict(zip(by, key)),
                    "lang": lang,
                    "n_pairs": len(group),
                    "acc_en": group[reference].mean(),
                    "acc_lang": group[lang].mean(),
                    "gap": difference.mean(),
                    "ci_low": low,
                    "ci_high": high,
                    "only_en_correct": only_ref,
                    "only_lang_correct": only_lang,
                    "p": p,
                    "partial_gap": (part[reference] - part[lang]).mean(),
                }
            )
    table = pd.DataFrame(rows)
    if not table.empty:
        table.insert(table.columns.get_loc("p") + 1, "p_holm", holm(table.p.tolist()))
    return table


def smd_table(scores: pd.DataFrame, n_samples: int = 1000) -> pd.DataFrame:
    """XLGoBench's curve measures, for tasks tested at enough complexity levels."""
    rows = []
    correct = _paired(scores, "correct")
    for lang in [x for x in scores.lang.unique() if x != "en"]:
        for (model, task), group in correct.groupby(["model", "task"], sort=False):
            group = group.dropna(subset=["en", lang])
            levels = {c: g for c, g in group.groupby("complexity")}
            if len(levels) < MIN_LEVELS_FOR_CURVE:
                continue
            n = min(len(g) for g in levels.values())
            en = np.stack([g["en"].to_numpy()[:n] for g in levels.values()])
            other = np.stack([g[lang].to_numpy()[:n] for g in levels.values()])
            fit = smd_analysis(np.array(list(levels)), en, other, n_samples)
            rows.append({"model": model, "task": task, "lang": lang, "n_per_level": n, **fit})
    return pd.DataFrame(rows)


def analyze(run_dir: Path) -> dict[str, pd.DataFrame]:
    scores = score_run(run_dir)
    tables = {
        "scores": scores,
        "accuracy_overall": accuracy_table(scores, ["model", "lang"]),
        "accuracy_by_task": accuracy_table(scores, ["model", "task", "lang"]),
        "accuracy_by_difficulty": accuracy_table(scores, ["model", "difficulty", "lang"]),
        "accuracy_by_cell": accuracy_table(
            scores, ["model", "task", "difficulty", "complexity", "lang"]
        ),
        "gap_overall": gap_table(scores, ["model"]),
        "gap_by_task": gap_table(scores, ["model", "task"]),
        "gap_by_difficulty": gap_table(scores, ["model", "difficulty"]),
        "smd": smd_table(scores),
    }
    out = run_dir / "metrics"
    out.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.6g", lineterminator="\n")
    return tables
