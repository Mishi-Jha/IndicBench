"""Turn raw model text into a score. No LLM judge is involved."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from .tasks import get_task

_THINK = re.compile(r"<think>.*?(</think>|\Z)", re.DOTALL)


@dataclass
class Score:
    outcome: str  # "correct", "wrong", "unparsed" or "refusal"
    correct: bool
    partial: float
    prediction: Any = None


def to_ascii_digits(text: str) -> str:
    """Accept Devanagari, Bengali and other decimal digits, and the Unicode minus sign."""
    return "".join(
        str(unicodedata.digit(ch)) if ord(ch) > 127 and unicodedata.category(ch) == "Nd" else ch
        for ch in text.replace("\u2212", "-")
    )


def extract_answer(text: str, key: str) -> Any:
    """Value of `key` in the last JSON object that has it. Raise ValueError if there is none."""
    text = to_ascii_digits(_THINK.sub("", text))
    decoder, found, position = json.JSONDecoder(), [], text.find("{")
    while position != -1:
        try:
            value, end = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            end = position + 1
        else:
            if isinstance(value, dict) and key in value:
                found.append(value[key])
        position = text.find("{", end)
    if not found:
        raise ValueError(f"no JSON object with key {key!r}")
    return found[-1]


def score_text(task_name: str, text: str, gold: Any, finish: str = "stop") -> Score:
    task = get_task(task_name)
    if finish == "refusal":
        return Score("refusal", False, 0.0)
    try:
        prediction = task.normalize(extract_answer(text, task.answer_key))
    except (ValueError, OverflowError):
        return Score("unparsed", False, 0.0)
    correct = task.is_correct(prediction, gold)
    return Score(
        "correct" if correct else "wrong",
        correct,
        task.partial_credit(prediction, gold),
        prediction,
    )
