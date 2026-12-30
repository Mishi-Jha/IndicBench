"""Shortest path in a social graph whose shortest path is unique by construction."""

from __future__ import annotations

import random
from collections import defaultdict, deque
from typing import Any

from .base import Puzzle, Task, as_id_list, make_ids, register, shuffled

RELATIONS = ("friend", "coworker", "neighbour", "classmate", "relative")
N_CHAINS = 2  # bypass chains, each one hop longer than the backbone


def _distances(edges: set[tuple[str, str]], origin: str) -> dict[str, int]:
    adjacent = defaultdict(list)
    for u, v in edges:
        adjacent[u].append(v)
        adjacent[v].append(u)
    dist, queue = {origin: 0}, deque([origin])
    while queue:
        u = queue.popleft()
        for v in adjacent[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


@register
class GraphSP(Task):
    name = "graph_sp"
    title = "Graph shortest path"
    answer_key = "path"
    answer_format = '{"path": ["X0001", "X0002", ...]}'
    complexity_measure = "number of edges"

    def generate(self, complexity: int, rng: random.Random, allow_short: bool = False) -> Puzzle:
        """Backbone of length d, bypass chains of length d + 1, then safe noise edges.

        Below 15 edges d is 2, so the answer is one person between source and target and the
        source's best-connected contact is often right. `allow_short` permits this and is
        needed only to regenerate pilot-v1 and pilot-v2.
        """
        minimum = 8 if allow_short else 15
        if complexity < minimum:
            raise ValueError(f"graph_sp needs complexity >= {minimum} edges")
        d = max(2, complexity // 5)
        for _ in range(200):
            ids = make_ids((d + 1) + N_CHAINS * d, rng)
            backbone, rest = ids[: d + 1], ids[d + 1 :]
            source, target = backbone[0], backbone[-1]
            edges = set(zip(backbone, backbone[1:]))
            for c in range(N_CHAINS):
                chain = [source, *rest[c * d : (c + 1) * d], target]
                edges |= set(zip(chain, chain[1:]))
            pairs = [(u, v) for i, u in enumerate(ids) for v in ids[i + 1 :]]
            for u, v in shuffled(pairs, rng):
                if len(edges) == complexity:
                    break
                if (u, v) in edges or (v, u) in edges:
                    continue
                ds, dt = _distances(edges, source), _distances(edges, target)
                # Keep only edges that open no route of length <= d.
                if min(ds[u] + 1 + dt[v], ds[v] + 1 + dt[u]) > d:
                    edges.add((u, v))
            if len(edges) == complexity:
                records = []
                for u, v in shuffled(sorted(edges), rng):
                    u, v = (u, v) if rng.random() < 0.5 else (v, u)
                    records.append({"template": f"record_{rng.choice(RELATIONS)}", "u": u, "v": v})
                params = {"source": source, "target": target}
                return Puzzle(self.name, complexity, params, records, backbone, ids)
        raise RuntimeError(f"could not reach {complexity} edges with backbone length {d}")

    def solve(self, puzzle: Puzzle) -> list[str]:
        """Breadth-first layers with path counts; raise unless there is exactly one path."""
        adjacent = defaultdict(set)
        for r in puzzle.records:
            adjacent[r["u"]].add(r["v"])
            adjacent[r["v"]].add(r["u"])
        source, target = puzzle.params["source"], puzzle.params["target"]
        n_paths, parent, layer, seen = {source: 1}, {}, [source], {source}
        while layer and target not in seen:
            following: dict[str, int] = defaultdict(int)
            for u in layer:
                for v in adjacent[u] - seen:
                    following[v] += n_paths[u]
                    parent[v] = u
            n_paths, layer = following, list(following)
            seen |= following.keys()
        if target not in seen:
            raise ValueError("target unreachable")
        if n_paths[target] != 1:
            raise ValueError("shortest path is not unique")
        path = [target]
        while path[-1] != source:
            path.append(parent[path[-1]])
        return path[::-1]

    def normalize(self, value: Any) -> list[str]:
        return as_id_list(value)
