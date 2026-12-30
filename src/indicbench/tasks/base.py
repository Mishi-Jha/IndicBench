"""Task interface.

A `Puzzle` is language independent: it holds the facts, already in the order in which
they will be shown, and the gold answer. Rendering in a language only fills templates,
so every language version of an item is the same puzzle by construction.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Puzzle:
    task: str
    complexity: int
    params: dict[str, Any]  # template fields for the intro and the question
    records: list[dict[str, Any]]  # each has a "template" name plus that template's fields
    answer: Any
    entities: list[str]


class Task(ABC):
    name: str
    title: str
    answer_key: str
    answer_format: str
    complexity_measure: str

    @abstractmethod
    def generate(self, complexity: int, rng: random.Random) -> Puzzle:
        """Build one puzzle with a unique answer. Subclasses may add keyword options."""

    @abstractmethod
    def solve(self, puzzle: Puzzle) -> Any:
        """Solve from the rendered facts alone, by a route separate from `generate`."""

    @abstractmethod
    def normalize(self, value: Any) -> Any:
        """Coerce a parsed model answer to canonical form. Raise ValueError if malformed."""

    def is_correct(self, prediction: Any, gold: Any) -> bool:
        return prediction == gold

    def partial_credit(self, prediction: Any, gold: Any) -> float:
        """Secondary score in [0, 1]. Default: share of gold positions matched."""
        if not isinstance(gold, list):
            return float(prediction == gold)
        return sum(p == g for p, g in zip(prediction, gold)) / max(len(gold), len(prediction), 1)

    def note_fields(self, puzzle: Puzzle) -> dict[str, Any]:
        return {}


TASKS: dict[str, Task] = {}


def register(cls: type[Task]) -> type[Task]:
    TASKS[cls.name] = cls()
    return cls


def get_task(name: str) -> Task:
    if name not in TASKS:
        raise KeyError(f"unknown task {name!r}; available: {sorted(TASKS)}")
    return TASKS[name]


# X is never used, so the placeholder ids in the output format cannot collide with real ones.
_LETTERS = "ABCDEFGHJKLMNPQRSTUVWYZ"


def make_ids(n: int, rng: random.Random) -> list[str]:
    """`n` distinct ids such as "K5552" (one letter, four digits, as in XLGoBench)."""
    seen: dict[str, None] = {}
    while len(seen) < n:
        seen[f"{rng.choice(_LETTERS)}{rng.randint(1000, 9999)}"] = None
    return list(seen)


def as_id(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"expected an id string, got {value!r}")
    return value.strip().upper()


def as_id_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"expected a list, got {value!r}")
    return [as_id(v) for v in value]


def shuffled(items: Iterable[Any], rng: random.Random) -> list[Any]:
    out = list(items)
    rng.shuffle(out)
    return out
