"""Tournament ranking: recover the unique total order from shuffled match results."""

from __future__ import annotations

import random
from typing import Any

from .base import Puzzle, Task, as_id_list, make_ids, register, shuffled


def players_for(edges: int) -> int:
    """About one player per three matches (XLGoBench), but enough to host `edges` pairs."""
    n = max(3, round(edges / 3))
    while n * (n - 1) // 2 < edges:
        n += 1
    return n


@register
class TournamentRank(Task):
    name = "trank"
    title = "Tournament ranking"
    answer_key = "ranking"
    answer_format = '{"ranking": ["X0001", "X0002", ...]}'
    complexity_measure = "number of matches"

    def generate(self, complexity: int, rng: random.Random) -> Puzzle:
        if complexity < 2:
            raise ValueError("trank needs complexity >= 2")
        order = make_ids(players_for(complexity), rng)
        # Consecutive matches form a Hamiltonian path, which makes the order unique.
        matches = list(zip(order, order[1:]))
        extra = [(w, l) for i, w in enumerate(order) for l in order[i + 2 :]]
        matches += rng.sample(extra, complexity - len(matches))
        records = [{"template": "record", "winner": w, "loser": l} for w, l in matches]
        return Puzzle(self.name, complexity, {}, shuffled(records, rng), order, order)

    def solve(self, puzzle: Puzzle) -> list[str]:
        """Kahn's algorithm; raise if more than one player is ever available."""
        beaten_by: dict[str, set[str]] = {}
        for r in puzzle.records:
            beaten_by.setdefault(r["winner"], set())
            beaten_by.setdefault(r["loser"], set()).add(r["winner"])
        ranking = []
        while beaten_by:
            free = [p for p, winners in beaten_by.items() if not winners]
            if len(free) != 1:
                raise ValueError("ranking is not unique")
            ranking.append(free[0])
            del beaten_by[free[0]]
            for winners in beaten_by.values():
                winners.discard(free[0])
        return ranking

    def normalize(self, value: Any) -> list[str]:
        return as_id_list(value)
