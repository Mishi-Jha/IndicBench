"""Tournament ranking: recover the unique total order from shuffled match results."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable
from typing import Any

from .base import Puzzle, Task, as_id_list, make_ids, register, shuffled


def players_for(edges: int, max_density: float = 0.5) -> int:
    """About one player per three matches (XLGoBench), but enough that at most `max_density`
    of all possible pairs have met. If nearly everyone has met, counting wins is enough.
    """
    n = max(3, round(edges / 3))
    while n * (n - 1) // 2 * max_density < edges:
        n += 1
    return n


def _first_seen(names: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(names))


def solved_by_shortcut(order: list[str], records: list[dict]) -> bool:
    """Whether reading order or a win/loss count could give the ranking `order`.

    A count is ruled out only if some weaker player has a strictly better count than a
    stronger one, so that it fails however ties are broken.
    """
    winners, losers = [r["winner"] for r in records], [r["loser"] for r in records]
    mentions = [name for r in records for name in (r["winner"], r["loser"])]
    if order in (_first_seen(mentions), _first_seen(winners + losers)):
        return True
    wins, losses = Counter(winners), Counter(losers)
    counts = (
        [wins[p] for p in order],
        [-losses[p] for p in order],
        [wins[p] - losses[p] for p in order],
    )
    return any(count == sorted(count, reverse=True) for count in counts)


@register
class TournamentRank(Task):
    name = "trank"
    title = "Tournament ranking"
    answer_key = "ranking"
    answer_format = '{"ranking": ["X0001", "X0002", ...]}'
    complexity_measure = "number of matches"

    def generate(self, complexity: int, rng: random.Random, screened: bool = True) -> Puzzle:
        """Redraw puzzles that `solved_by_shortcut` accepts. Below 9 matches too few distinct
        tournaments survive this. `screened=False` is needed only to regenerate pilot-v1 and
        pilot-v2; it also lets nearly every pair meet.
        """
        minimum = 9 if screened else 2
        if complexity < minimum:
            raise ValueError(f"trank needs complexity >= {minimum}")
        n_players = players_for(complexity) if screened else players_for(complexity, 1.0)
        while True:
            puzzle = self._draw(complexity, n_players, rng)
            if not (screened and solved_by_shortcut(puzzle.answer, puzzle.records)):
                return puzzle

    def _draw(self, complexity: int, n_players: int, rng: random.Random) -> Puzzle:
        order = make_ids(n_players, rng)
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
