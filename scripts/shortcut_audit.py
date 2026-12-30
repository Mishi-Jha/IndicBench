"""Score simple guessing rules on freshly generated puzzles.

A rule that skips the intended reasoning should do no better than a random valid answer.
No model is involved. Usage: python scripts/shortcut_audit.py TASK LEVEL [LEVEL ...] [-n N]
Levels and puzzles that the generators now refuse need --options, for example
  trank 2 4 7 --options '{"screened": false}'
  graph_sp 8 10 12 --options '{"allow_short": true}'
  prdsa 4 6 --options '{"screened": false, "sequence_length": 3}'
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from math import comb, factorial

from indicbench.tasks import Puzzle, get_task


def first_seen(puzzle: Puzzle, *fields: str) -> list[str]:
    return list(dict.fromkeys(r[f] for r in puzzle.records for f in fields))


def slt(p: Puzzle, rng: random.Random) -> dict:
    def run(records, use_a=True, use_b=True):
        w, out = p.params["w0"], []
        for r in records:
            w = (r["a"] if use_a else 1) * w + (r["b"] if use_b else 0)
            out.append(w)
        return out

    by_src, at, ordered = {r["src"]: r for r in p.records}, p.params["start"], []
    while at in by_src:
        ordered.append(by_src[at])
        at = by_src[at]["dst"]
    return {
        "listed order": run(p.records),
        "right order, no multiply": run(ordered, use_a=False),
        "right order, no add": run(ordered, use_b=False),
        "additions only (b values)": [r["b"] for r in ordered],
    }


def slt_final(p: Puzzle, rng: random.Random) -> dict:
    """Not scored by the benchmark; shows how guessable single values are."""
    return {f"every value is {v}": [v] * len(p.answer) for v in (0, 1, -1)}


def dsa(p: Puzzle, rng: random.Random) -> dict:
    keys = p.params["sequence"].split(", ")
    go = {(r["src"], str(r["key"])): r["dst"] for r in p.records}
    start = p.params["start"]
    return {
        "RANDOM": rng.choice(p.entities),
        "starting room": start,
        "first key only": go[start, keys[0]],
        "last key only": go[start, keys[-1]],
        "first two keys": go[go[start, keys[0]], keys[1]],
        "most mentioned destination": Counter(r["dst"] for r in p.records).most_common(1)[0][0],
    }


def prdsa(p: Puzzle, rng: random.Random) -> dict:
    keys, start = p.params["sequence"].split(", "), p.params["start"]
    rows = {(r["src"], str(r["key"])): r for r in p.records}

    def pair(room, key):
        r = rows[room, key]
        return [r["dst1"], r["dst2"]]

    mentions = Counter()
    reachable, two = {start}, {start}
    for i, key in enumerate(keys):
        reachable = {d for x in reachable for d in pair(x, key)}
        if i < 2:
            two = {d for x in two for d in pair(x, key)}
    for r in p.records:
        mentions.update((r["dst1"], r["dst2"]))
    beam = {start: 1.0}  # keep only the two likeliest rooms after every key
    for key in keys:
        mass = Counter()
        for x, m in beam.items():
            r = rows[x, key]
            mass[r["dst1"]] += m * float(r["p1"])
            mass[r["dst2"]] += m * float(r["p2"])
        beam = dict(mass.most_common(2))
    guesses = {
        "RANDOM": rng.sample(p.entities, 2),
        "first key only": pair(start, keys[0]),
        "last key from start": pair(start, keys[-1]),
        "most mentioned rooms": [d for d, _ in mentions.most_common(2)],
        "track only the two likeliest rooms": list(beam),
        "random reachable rooms": rng.sample(sorted(reachable), 2),
    }
    return {
        **{k: sorted(v) for k, v in guesses.items()},
        **{
            rule: sorted(sorted(scores, key=lambda room: -scores[room])[:2])
            for rule, scores in get_task("prdsa").shortcut_scores(p.params, p.records).items()
        },
    }


def graph_sp(p: Puzzle, rng: random.Random) -> dict:
    s, t = p.params["source"], p.params["target"]
    near = defaultdict(list)
    for r in p.records:
        near[r["u"]].append(r["v"])
        near[r["v"]].append(r["u"])

    def walk(origin, goal, choose):
        """Unvisited contact picked by `choose`; go to the goal as soon as it is a contact."""
        path = [origin]
        while path[-1] != goal:
            options = [v for v in near[path[-1]] if v not in path]
            if not options:
                break
            path.append(goal if goal in options else choose(options))
        return path

    def hub(options):
        return max(options, key=lambda v: len(near[v]))

    return {
        "direct link": [s, t],
        "source, its first listed contact, target": [s, near[s][0], t],
        "source, target's first listed contact, target": [s, near[t][0], t],
        "source, its best-connected contact, target": [
            s,
            max((v for v in near[s] if v != t), key=lambda v: len(near[v])),
            t,
        ],
        "RANDOM walk": walk(s, t, rng.choice),
        "walk to the first listed contact": walk(s, t, lambda options: options[0]),
        "walk to the best-connected contact": walk(s, t, hub),
        "the same, from the target": walk(t, s, hub)[::-1],
    }


def trank(p: Puzzle, rng: random.Random) -> dict:
    wins, losses = Counter(), Counter()
    for r in p.records:
        wins[r["winner"]] += 1
        losses[r["loser"]] += 1
    seen = first_seen(p, "winner", "loser")
    return {
        "RANDOM": rng.sample(p.entities, len(p.entities)),
        "order of first mention": seen,
        "winners first, then losers": list(
            dict.fromkeys(first_seen(p, "winner") + first_seen(p, "loser"))
        ),
        "most wins": sorted(seen, key=lambda x: -wins[x]),
        "fewest losses": sorted(seen, key=lambda x: losses[x]),
        "wins minus losses": sorted(seen, key=lambda x: losses[x] - wins[x]),
    }


RULES = {
    "slt": [slt, slt_final],
    "dsa": [dsa],
    "prdsa": [prdsa],
    "graph_sp": [graph_sp],
    "trank": [trank],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=RULES)
    parser.add_argument("levels", type=int, nargs="+")
    parser.add_argument("-n", type=int, default=2000)
    parser.add_argument("--options", type=json.loads, default={}, help="generator options, JSON")
    args = parser.parse_args()
    task = get_task(args.task)
    for level in args.levels:
        hits, sizes, lengths = Counter(), Counter(), Counter()
        for i in range(args.n):
            puzzle = task.generate(
                level, random.Random(f"audit|{args.task}|{level}|{i}"), **args.options
            )
            sizes[len(puzzle.entities)] += 1
            if isinstance(puzzle.answer, list):
                lengths[len(puzzle.answer)] += 1
            rng = random.Random(i)
            for rules in RULES[args.task]:
                for name, guess in rules(puzzle, rng).items():
                    hits[name] += guess == puzzle.answer
        n = max(sizes)
        chance = {"dsa": 1 / n, "prdsa": 1 / comb(n, 2), "trank": 1 / factorial(n)}
        note = f"{chance[args.task]:.2%}" if args.task in chance else "n/a"
        print(
            f"\n{args.task} level {level}: {n} names, answer length {dict(lengths)}, chance {note}"
        )
        for name, count in hits.items():
            print(f"  {count / args.n:7.1%}  {name}")


if __name__ == "__main__":
    main()
