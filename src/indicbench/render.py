"""Load language templates and render language-independent puzzles as prompts."""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from importlib import resources
from string import Template

import yaml

from .tasks import Puzzle, get_task

LANGUAGES = {"en": "English", "hi": "Hindi", "bn": "Bengali"}
MODES = ("direct", "cot")
_FIELD = re.compile(r"\$(\w+)")


@lru_cache
def _raw(lang: str) -> str:
    path = resources.files("indicbench") / "templates" / f"{lang}.yaml"
    if not path.is_file():
        raise ValueError(f"no templates for language {lang!r}")
    return path.read_text(encoding="utf-8")


@lru_cache
def load_templates(lang: str) -> dict:
    return yaml.safe_load(_raw(lang))


def template_hash(lang: str) -> str:
    return hashlib.sha256(_raw(lang).encode("utf-8")).hexdigest()


def flat_templates(lang: str) -> dict[str, str]:
    data = load_templates(lang)
    out = {f"{t}.{k}": v for t, group in data["tasks"].items() for k, v in group.items()}
    out |= {f"instructions.{k}": v for k, v in data["instructions"].items()}
    return out


def template_problems(lang: str, reference: str = "en") -> list[str]:
    """Structural audit: same keys as the reference, and the same placeholders in each."""
    ref, own = flat_templates(reference), flat_templates(lang)
    problems = [f"{lang}: missing {k}" for k in ref.keys() - own.keys()]
    problems += [f"{lang}: unexpected {k}" for k in own.keys() - ref.keys()]
    for key in ref.keys() & own.keys():
        want, got = set(_FIELD.findall(ref[key])), set(_FIELD.findall(own[key]))
        if want != got:
            problems.append(f"{lang}: {key} has fields {sorted(got)}, expected {sorted(want)}")
    return problems


def _fill(text: str, fields: dict) -> str:
    return Template(text).substitute(fields)  # raises on a missing field


def render(puzzle: Puzzle, lang: str, mode: str = "direct", instruction_lang: str = "en") -> str:
    """`instruction_lang` is "en" (XLGoBench's choice) or "native" (the puzzle language)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    task = get_task(puzzle.task)
    text = load_templates(lang)["tasks"][puzzle.task]
    rules = load_templates(lang if instruction_lang == "native" else instruction_lang)[
        "instructions"
    ]
    facts = "\n".join(
        f"{i}. {_fill(text[r['template']], r)}" for i, r in enumerate(puzzle.records, 1)
    )
    note = _fill(rules[f"note_{puzzle.task}"], task.note_fields(puzzle))
    instruction = _fill(rules[mode], {"format": task.answer_format, "note": note})
    return "\n\n".join(
        [
            _fill(text["intro"], puzzle.params),
            facts,
            _fill(text["question"], puzzle.params),
            instruction,
        ]
    )
