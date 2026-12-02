"""Adaptive randomized greedy refinement for Torso Decompositions.

Unlike a static priority ordering, this heuristic updates degrees and fill costs
after every eliminated vertex.  It is designed to refine the Pareto archive
produced by the GPU neural-policy search.
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass
from time import perf_counter

from .torso import Evaluation, Graph, ParetoArchive, SearchReport, add_permutation_front


@dataclass(frozen=True)
class DynamicRun:
    mode: str
    alpha: float
    seed: int
    full_width: int


def dynamic_order(
    graph: Graph,
    *,
    mode: str = "weighted",
    alpha: float = 0.35,
    shortlist: int = 20,
    choice_count: int = 1,
    seed: int = 0,
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Construct an ordering while continuously updating the filled graph.

    ``mode`` may be ``degree``, ``fill``, or ``weighted``.  A shortlist avoids
    calculating fill costs for every active vertex.  ``choice_count > 1`` turns
    the greedy heuristic into a randomized metaheuristic by sampling among the
    best few candidates with exponentially decreasing probability.
    """
    if mode not in {"degree", "fill", "weighted"}:
        raise ValueError("mode must be degree, fill, or weighted")
    if shortlist < 1 or choice_count < 1:
        raise ValueError("shortlist and choice_count must be positive")

    rng = random.Random(seed)
    n = graph.size
    work = [set(neighbors) for neighbors in graph.adjacency]
    active = set(range(n))
    permutation: list[int] = []
    outdegrees: list[int] = []

    while active:
        candidates = heapq.nsmallest(
            min(shortlist, len(active)),
            active,
            key=lambda vertex: (len(work[vertex]), vertex),
        )
        scored: list[tuple[tuple[float, ...], int]] = []
        for vertex in candidates:
            neighbors = work[vertex]
            degree = len(neighbors)
            existing_links = sum(len(work[item] & neighbors) for item in neighbors) // 2
            fill = degree * (degree - 1) // 2 - existing_links
            if mode == "degree":
                key = (float(degree), float(fill))
            elif mode == "fill":
                key = (float(fill), float(degree))
            else:
                key = (degree + alpha * fill / max(1, degree), float(fill))
            scored.append((key, vertex))
        scored.sort()
        top = scored[: min(choice_count, len(scored))]
        weights = [math.exp(-1.4 * index) for index in range(len(top))]
        vertex = rng.choices([item[1] for item in top], weights=weights, k=1)[0]

        neighbors = set(work[vertex])
        permutation.append(vertex)
        outdegrees.append(len(neighbors))
        # A set update performs the clique fill in optimized C code.
        for neighbor in neighbors:
            work[neighbor].update(neighbors)
            work[neighbor].discard(neighbor)
            work[neighbor].discard(vertex)
        work[vertex].clear()
        active.remove(vertex)

    suffix = [0] * n
    running = 0
    for index in range(n - 1, -1, -1):
        running = max(running, outdegrees[index])
        suffix[index] = running
    full_width = max(outdegrees)
    if full_width > 500:
        suffix = [501] * n
    return tuple(permutation), tuple(suffix), full_width


def dynamic_search(
    graph: Graph,
    runs: int = 12,
    seed: int = 1000,
    archive_limit: int = 20,
) -> tuple[SearchReport, tuple[DynamicRun, ...]]:
    """Run a reproducible portfolio of adaptive greedy metaheuristics."""
    if runs < 1:
        raise ValueError("runs must be positive")
    started = perf_counter()
    archive = ParetoArchive(archive_limit)
    details: list[DynamicRun] = []
    alphas = (0.05, 0.15, 0.3, 0.5, 0.8, 1.2)
    modes = ("degree", "fill", "weighted")

    for index in range(runs):
        mode = modes[index % len(modes)]
        alpha = alphas[index % len(alphas)]
        permutation, suffix_widths, full_width = dynamic_order(
            graph,
            mode=mode,
            alpha=alpha,
            shortlist=(12, 20, 32)[index % 3],
            choice_count=(1, 2, 3)[index % 3],
            seed=seed + index,
        )
        evaluation = Evaluation((), suffix_widths)
        add_permutation_front(archive, permutation, evaluation)
        details.append(DynamicRun(mode, alpha, seed + index, full_width))

    report = SearchReport(
        tuple(archive.solutions),
        evaluations=runs,
        accepted_moves=runs,
        elapsed_seconds=perf_counter() - started,
    )
    return report, tuple(details)

