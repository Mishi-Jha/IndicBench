"""Room-and-key automata: deterministic (DSA) and probabilistic (Pr-DSA)."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from fractions import Fraction
from typing import Any

from .base import Puzzle, Task, as_id, as_id_list, make_ids, register, shuffled

N_KEYS = 2


def _sequence(length: int, rng: random.Random) -> list[int]:
    return [rng.randint(1, N_KEYS) for _ in range(length)]


@register
class DSA(Task):
    name = "dsa"
    title = "Discrete state automaton"
    answer_key = "state"
    answer_format = '{"state": "X0001"}'
    complexity_measure = "number of rooms (= length of the key sequence)"

    def generate(self, complexity: int, rng: random.Random, balanced: bool = True) -> Puzzle:
        """Two lazy answers, the starting room and the room behind the first key, are each
        right with probability 1/n, the same as a random guess among n rooms.

        Without balancing, short walks favour them strongly: with 2 rooms and 2 keys the walk
        always ends where it began. Excluding them instead would let a model gain by
        elimination. Three rooms are refused because even balanced walks are then too easy to
        shortcut: the last key alone gives the answer 63% of the time. `balanced=False` is
        needed only to regenerate pilot-v1.
        """
        minimum = 4 if balanced else 2
        if complexity < minimum:
            raise ValueError(f"dsa needs complexity >= {minimum}")
        if not balanced:
            return self._draw(complexity, rng)
        wanted = min(rng.randrange(complexity), 2)  # 0: start, 1: first step, 2: any other
        while True:
            puzzle = self._draw(complexity, rng)
            start, first_step = self.lazy_answers(puzzle)
            if wanted == {start: 0, first_step: 1}.get(puzzle.answer, 2):
                return puzzle

    @staticmethod
    def lazy_answers(puzzle: Puzzle) -> tuple[str, str]:
        """The starting room, and the room reached with the first key alone."""
        start, key = puzzle.params["start"], puzzle.params["sequence"].split(", ")[0]
        (first_step,) = [
            r["dst"] for r in puzzle.records if r["src"] == start and str(r["key"]) == key
        ]
        return start, first_step

    def _draw(self, complexity: int, rng: random.Random) -> Puzzle:
        rooms = make_ids(complexity, rng)
        table = {
            (room, key): rng.choice([r for r in rooms if r != room])
            for room in rooms
            for key in range(1, N_KEYS + 1)
        }
        start, sequence = rng.choice(rooms), _sequence(complexity, rng)
        state = start
        for key in sequence:
            state = table[state, key]
        records = [
            {"template": "record", "src": s, "key": k, "dst": d} for (s, k), d in table.items()
        ]
        params = {"start": start, "sequence": ", ".join(map(str, sequence))}
        return Puzzle(self.name, complexity, params, shuffled(records, rng), state, rooms)

    def solve(self, puzzle: Puzzle) -> str:
        state = puzzle.params["start"]
        for key in puzzle.params["sequence"].split(", "):
            (state,) = [
                r["dst"] for r in puzzle.records if r["src"] == state and str(r["key"]) == key
            ]
        return state

    def normalize(self, value: Any) -> str:
        return as_id(value)


@register
class PrDSA(Task):
    name = "prdsa"
    title = "Probabilistic automaton"
    answer_key = "states"
    answer_format = '{"states": ["X0001", "X0002", ...]}'
    complexity_measure = "number of rooms"
    top_k = 2

    def generate(
        self,
        complexity: int,
        rng: random.Random,
        screened: bool = True,
        sequence_length: int = 4,
    ) -> Puzzle:
        """Redraw puzzles that `solved_by_shortcut` accepts, so that the probabilities of
        different paths into the same room have to be added up. No released dataset uses
        `screened=False`; it exists to measure what the screening changes.
        """
        minimum = 6 if screened else 4
        if complexity < minimum:
            raise ValueError(f"prdsa needs complexity >= {minimum}")
        for _ in range(1000):
            rooms = make_ids(complexity, rng)
            records = []
            for room in rooms:
                for key in range(1, N_KEYS + 1):
                    d1, d2 = rng.sample([r for r in rooms if r != room], 2)
                    p = rng.choice([1, 2, 3, 4, 6, 7, 8, 9])
                    records.append(
                        {
                            "template": "record",
                            "src": room,
                            "key": key,
                            "dst1": d1,
                            "p1": f"0.{p}",
                            "dst2": d2,
                            "p2": f"0.{10 - p}",
                        }
                    )
            sequence = _sequence(sequence_length, rng)
            params = {
                "start": rng.choice(rooms),
                "sequence": ", ".join(map(str, sequence)),
                "k": self.top_k,
            }
            ranked = self._ranked(params, records)
            # The top-k set must be unique: no tie across the cut.
            if len(ranked) > self.top_k and ranked[self.top_k - 1][1] > ranked[self.top_k][1]:
                answer = sorted(room for room, _ in ranked[: self.top_k])
                if screened and self.solved_by_shortcut(params, records, answer):
                    continue
                return Puzzle(self.name, complexity, params, shuffled(records, rng), answer, rooms)
        raise RuntimeError("could not build a prdsa puzzle with a unique top-k set")

    @staticmethod
    def shortcut_scores(params: dict, records: list[dict]) -> dict[str, dict[str, Fraction | int]]:
        """Score per room under four incomplete strategies, each naming its top rooms."""
        table = {
            (r["src"], str(r["key"])): [
                (r["dst1"], Fraction(r["p1"])),
                (r["dst2"], Fraction(r["p2"])),
            ]
            for r in records
        }
        keys, room = params["sequence"].split(", "), params["start"]
        for key in keys[:-1]:
            room = max(table[room, key], key=lambda exit_: exit_[1])[0]
        paths = [(params["start"], Fraction(1))]
        for key in keys:
            paths = [(d, mass * p) for at, mass in paths for d, p in table[at, key]]
        best_path: dict[str, Fraction] = defaultdict(Fraction)
        for end, mass in paths:
            best_path[end] = max(best_path[end], mass)
        popularity: dict[str, Fraction] = defaultdict(Fraction)
        for (_, key), exits in table.items():
            if key == keys[-1]:
                for d, p in exits:
                    popularity[d] += p
        return {
            "likeliest step each time, then both exits": {d: 1 for d, _ in table[room, keys[-1]]},
            "ends of the likeliest single paths": dict(best_path),
            "count paths, ignore probabilities": dict(Counter(d for d, _ in paths)),
            "last key only, from any room": dict(popularity),
        }

    @classmethod
    def solved_by_shortcut(cls, params: dict, records: list[dict], answer: list[str]) -> bool:
        """Whether a shortcut could name `answer`, however it breaks ties."""
        for scores in cls.shortcut_scores(params, records).values():
            rest = [score for room, score in scores.items() if room not in answer]
            if min(scores.get(room, 0) for room in answer) >= max(rest, default=0):
                return True
        return False

    @staticmethod
    def _ranked(params: dict, records: list[dict]) -> list[tuple[str, Fraction]]:
        table = {(r["src"], str(r["key"])): r for r in records}
        dist = {params["start"]: Fraction(1)}
        for key in params["sequence"].split(", "):
            following: dict[str, Fraction] = defaultdict(Fraction)
            for room, mass in dist.items():
                r = table[room, key]
                following[r["dst1"]] += mass * Fraction(r["p1"])
                following[r["dst2"]] += mass * Fraction(r["p2"])
            dist = following
        return sorted(dist.items(), key=lambda kv: -kv[1])

    def solve(self, puzzle: Puzzle) -> list[str]:
        """Enumerate every path, instead of propagating the distribution."""
        keys = puzzle.params["sequence"].split(", ")
        totals: dict[str, Fraction] = defaultdict(Fraction)

        def walk(room: str, depth: int, mass: Fraction) -> None:
            if depth == len(keys):
                totals[room] += mass
                return
            for r in puzzle.records:
                if r["src"] == room and str(r["key"]) == keys[depth]:
                    walk(r["dst1"], depth + 1, mass * Fraction(r["p1"]))
                    walk(r["dst2"], depth + 1, mass * Fraction(r["p2"]))

        walk(puzzle.params["start"], 0, Fraction(1))
        return sorted(sorted(totals, key=lambda room: -totals[room])[: puzzle.params["k"]])

    def normalize(self, value: Any) -> list[str]:
        return sorted(as_id_list(value))  # order is not scored; duplicates stay wrong

    def partial_credit(self, prediction: list[str], gold: list[str]) -> float:
        return len(set(prediction) & set(gold)) / max(len(gold), len(prediction), 1)

    def note_fields(self, puzzle: Puzzle) -> dict[str, Any]:
        return {"k": puzzle.params["k"]}
