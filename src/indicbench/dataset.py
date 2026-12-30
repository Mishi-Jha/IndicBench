"""Reproducible dataset pipeline: configuration -> items.jsonl + manifest.json."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import __version__
from .render import LANGUAGES, flat_templates, load_templates, render, template_hash
from .render import template_problems
from .tasks import Puzzle, get_task


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    seed: int
    languages: list[str]
    tasks: dict[str, dict[str, int]]  # task -> {difficulty label: complexity}
    items_per_cell: int
    mode: str = "direct"
    instruction_lang: str = "en"
    task_options: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> DatasetSpec:
        spec = cls(**data)
        if "en" not in spec.languages:
            raise ValueError("English is the reference language and must be included")
        for lang in spec.languages:
            load_templates(lang)
        if unknown := spec.task_options.keys() - spec.tasks.keys():
            raise ValueError(f"task_options for tasks not in the dataset: {sorted(unknown)}")
        for task, levels in spec.tasks.items():
            get_task(task)
            if len(set(levels.values())) != len(levels):
                raise ValueError(f"{task}: two difficulty labels share one complexity")
        return spec


def item_rng(seed: int, task: str, complexity: int, index: int) -> random.Random:
    """Seed each item on its own, so adding tasks or levels never changes existing items."""
    key = f"indicbench|{seed}|{task}|{complexity}|{index}".encode()
    return random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))


def build_items(spec: DatasetSpec) -> Iterator[dict]:
    for task_name, levels in spec.tasks.items():
        task, options = get_task(task_name), spec.task_options.get(task_name, {})
        for difficulty, complexity in levels.items():
            for index in range(spec.items_per_cell):
                rng = item_rng(spec.seed, task_name, complexity, index)
                puzzle = task.generate(complexity, rng, **options)
                yield {
                    "item_id": f"{task_name}-c{complexity}-{index:03d}",
                    "task": task_name,
                    "difficulty": difficulty,
                    "complexity": complexity,
                    "answer": puzzle.answer,
                    "prompts": {
                        lang: render(puzzle, lang, spec.mode, spec.instruction_lang)
                        for lang in spec.languages
                    },
                    "puzzle": asdict(puzzle),
                }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_dataset(spec: DatasetSpec, out_dir: Path) -> dict:
    items = list(build_items(spec))
    problems = validate_items(items, spec.languages)
    if problems:
        raise ValueError("dataset failed validation:\n" + "\n".join(problems[:20]))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "items.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {
        "indicbench_version": __version__,
        "spec": asdict(spec),
        "n_items": len(items),
        "n_prompts": len(items) * len(spec.languages),
        "items_sha256": sha256_file(path),
        "templates": {
            lang: {
                "sha256": template_hash(lang),
                "validation_status": load_templates(lang)["validation_status"],
            }
            for lang in spec.languages
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


def load_dataset(path: Path) -> tuple[list[dict], dict]:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    actual = sha256_file(path / "items.jsonl")
    if actual != manifest["items_sha256"]:
        raise ValueError(f"{path / 'items.jsonl'} does not match its manifest hash")
    with (path / "items.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f], manifest


def validate_items(items: list[dict], languages: list[str]) -> list[str]:
    """Check templates, re-solve every puzzle, and check that the languages agree."""
    problems = [p for lang in languages for p in template_problems(lang)]
    duplicates = [i for i, n in Counter(item["item_id"] for item in items).items() if n > 1]
    problems += [f"duplicate id {i}" for i in duplicates]
    for item in items:
        puzzle, task = Puzzle(**item["puzzle"]), get_task(item["task"])
        try:
            solved = task.solve(puzzle)
        except ValueError as error:
            problems.append(f"{item['item_id']}: {error}")
            continue
        if solved != item["answer"]:
            problems.append(f"{item['item_id']}: solver got {solved}, gold is {item['answer']}")
        # Facts and entity mentions must be identical in number across languages.
        profiles = {
            lang: tuple(prompt.count(e) for e in puzzle.entities)
            for lang, prompt in item["prompts"].items()
        }
        if len(set(profiles.values())) != 1:
            problems.append(f"{item['item_id']}: entity mentions differ across languages")
    return problems


def write_audit_sheet(lang: str, path: Path) -> int:
    """Translation review sheet with the same columns the XLGoBench raters filled in."""
    source, target = flat_templates("en"), flat_templates(lang)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:  # BOM so Excel shows Indic text
        writer = csv.writer(f)
        writer.writerow(
            [
                "template",
                "ENGLISH_GROUNDTRUTH",
                f"{lang}_TRANSLATION",
                "Translation OK (Yes/No)",
                "Edited translation",
                "Comments",
                "Audit done?",
                "Issues found?",
                "Audit comments",
            ]
        )
        for key, text in source.items():
            writer.writerow([key, text, target[key], "", "", "", "", "", ""])
    return len(source)


__all__ = ["LANGUAGES", "DatasetSpec", "build_items", "load_dataset", "write_dataset"]
