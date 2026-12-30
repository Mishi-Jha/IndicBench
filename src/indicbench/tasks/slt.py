"""Sequential Linear Transforms: w[t+1] = a[t] * w[t] + b[t], with the records shuffled."""

from __future__ import annotations

import random
from typing import Any

from .base import Puzzle, Task, make_ids, register, shuffled

LIMIT = 9  # a, b and every wealth value stay in [-9, 9], as in XLGoBench


@register
class SLT(Task):
    name = "slt"
    title = "Sequential linear transforms"
    answer_key = "chain"
    answer_format = '{"chain": [v1, v2, ...]}'
    complexity_measure = "number of transactions"

    def generate(self, complexity: int, rng: random.Random, allow_short: bool = False) -> Puzzle:
        """Below 5 transactions, taking the entries in the listed order is right too often
        (51% with 2, 16% with 3, 4% with 4), so `allow_short` is needed to go there.
        """
        minimum = 1 if allow_short else 5
        if complexity < minimum:
            raise ValueError(f"slt needs complexity >= {minimum}")
        ids = make_ids(complexity + 1, rng)
        w0 = wealth = rng.randint(1, LIMIT)
        steps, chain = [], []
        for src, dst in zip(ids, ids[1:]):
            # a = 0 and b = 0 are skipped: a = 0 would make the earlier chain irrelevant.
            options = [
                (a, b)
                for a in range(-LIMIT, LIMIT + 1)
                for b in range(-LIMIT, LIMIT + 1)
                if a and b and abs(a * wealth + b) <= LIMIT
            ]
            a, b = rng.choice(options)
            wealth = a * wealth + b
            chain.append(wealth)
            steps.append({"template": "record", "src": src, "dst": dst, "a": a, "b": b})
        return Puzzle(
            self.name,
            complexity,
            {"start": ids[0], "w0": w0},
            shuffled(steps, rng),
            chain,
            ids,
        )

    def solve(self, puzzle: Puzzle) -> list[int]:
        by_src = {r["src"]: r for r in puzzle.records}
        at, wealth, chain = puzzle.params["start"], puzzle.params["w0"], []
        while at in by_src:
            r = by_src.pop(at)
            wealth = r["a"] * wealth + r["b"]
            chain.append(wealth)
            at = r["dst"]
        return chain

    def normalize(self, value: Any) -> list[int]:
        if not isinstance(value, list):
            raise ValueError("expected a list of integers")
        out = []
        for v in value:
            if isinstance(v, bool) or not isinstance(v, (int, float, str)):
                raise ValueError(f"not an integer: {v!r}")
            number = float(v)
            if not number.is_integer():
                raise ValueError(f"not an integer: {v!r}")
            out.append(int(number))
        return out

    def note_fields(self, puzzle: Puzzle) -> dict[str, Any]:
        return {"n": puzzle.complexity}
