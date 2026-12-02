"""Metaheuristic local search for ESA SpOC 3 Torso Decompositions."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter


@dataclass(frozen=True)
class Graph:
    adjacency: tuple[frozenset[int], ...]

    @property
    def size(self) -> int:
        return len(self.adjacency)

    @classmethod
    def from_edges(cls, edges: list[tuple[int, int]]) -> "Graph":
        if not edges:
            raise ValueError("graph needs at least one edge")
        n = max(max(edge) for edge in edges) + 1
        adjacency = [set() for _ in range(n)]
        for first, second in edges:
            if first == second or first < 0 or second < 0:
                raise ValueError("edges must connect distinct non-negative vertices")
            adjacency[first].add(second)
            adjacency[second].add(first)
        if any(not neighbors for neighbors in adjacency) and n > 1:
            raise ValueError("expected a connected graph with consecutive vertices")
        return cls(tuple(frozenset(neighbors) for neighbors in adjacency))


def load_graph(path: str | Path) -> Graph:
    edges = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) != 2:
            raise ValueError(f"line {line_number}: expected two vertex integers")
        edges.append((int(parts[0]), int(parts[1])))
    return Graph.from_edges(edges)


@dataclass(frozen=True)
class Evaluation:
    outdegrees: tuple[int, ...]  # indexed by permutation position
    suffix_widths: tuple[int, ...]

    def width(self, threshold: int) -> int:
        return self.suffix_widths[threshold]


def evaluate_permutation(
    graph: Graph,
    permutation: tuple[int, ...],
    maximum_full_width: int = 500,
) -> Evaluation:
    """Apply the official elimination/fill procedure.

    ESA guarantees that useful permutations have full elimination width at most
    500.  Its evaluator penalizes an ordering as width 501 for *every* threshold
    as soon as any elimination step exceeds that bound.  Mirroring that rule is
    important: otherwise a locally good-looking suffix can be rejected online.
    """
    n = graph.size
    if len(permutation) != n or set(permutation) != set(range(n)):
        raise ValueError("permutation must contain every vertex exactly once")
    position = [0] * n
    for index, vertex in enumerate(permutation):
        position[vertex] = index
    adjacency = [set(neighbors) for neighbors in graph.adjacency]
    outdegrees = [0] * n
    for index, vertex in enumerate(permutation):
        later = [neighbor for neighbor in adjacency[vertex] if position[neighbor] > index]
        outdegrees[index] = len(later)
        if len(later) > maximum_full_width:
            penalty = maximum_full_width + 1
            return Evaluation(tuple(outdegrees), (penalty,) * n)
        # Eliminating vertex makes its later neighbors a clique (fill edges).
        for left_index, left in enumerate(later):
            for right in later[left_index + 1 :]:
                adjacency[left].add(right)
                adjacency[right].add(left)
    suffix = [0] * n
    running = 0
    for index in range(n - 1, -1, -1):
        running = max(running, outdegrees[index])
        suffix[index] = running
    return Evaluation(tuple(outdegrees), tuple(suffix))


def leaderboard_hypervolume(solutions: list["TorsoSolution"] | tuple["TorsoSolution", ...]) -> int:
    """Return ESA's positive 2-D hypervolume (the site displays its negative).

    Objective points are ``(width, threshold)`` and the reference point is
    ``(n, n)``.  The official leaderboard score is ``-hypervolume``.
    """
    if not solutions:
        return 0
    n = len(solutions[0].permutation)
    points = sorted({(item.width, item.threshold) for item in solutions})
    area = 0
    best_y = n
    for width, threshold in points:
        if width < n and threshold < best_y:
            area += (n - width) * (best_y - threshold)
            best_y = threshold
    return area


@dataclass(frozen=True)
class TorsoSolution:
    permutation: tuple[int, ...]
    threshold: int
    width: int

    @property
    def torso_size(self) -> int:
        return len(self.permutation) - self.threshold

    @property
    def decision_vector(self) -> list[int]:
        return [*self.permutation, self.threshold]


def dominates(first: TorsoSolution, second: TorsoSolution) -> bool:
    return (
        first.threshold <= second.threshold
        and first.width <= second.width
        and (first.threshold < second.threshold or first.width < second.width)
    )


class ParetoArchive:
    def __init__(self, limit: int = 20):
        self.limit = limit
        self.solutions: list[TorsoSolution] = []

    def add(self, candidate: TorsoSolution) -> bool:
        if any(
            existing.threshold == candidate.threshold and existing.width == candidate.width
            or dominates(existing, candidate)
            for existing in self.solutions
        ):
            return False
        self.solutions = [item for item in self.solutions if not dominates(candidate, item)]
        self.solutions.append(candidate)
        self.solutions.sort(key=lambda item: (item.threshold, item.width))
        if len(self.solutions) > self.limit:
            self._trim()
        return True

    def _trim(self) -> None:
        """Keep objective-space extremes and evenly spread interior points."""
        if self.limit < 2:
            self.solutions = self.solutions[: self.limit]
            return
        selected = {0, len(self.solutions) - 1}
        while len(selected) < self.limit:
            remaining = [i for i in range(len(self.solutions)) if i not in selected]
            index = max(
                remaining,
                key=lambda i: min(abs(i - chosen) for chosen in selected),
            )
            selected.add(index)
        self.solutions = [self.solutions[i] for i in sorted(selected)]


def add_permutation_front(archive: ParetoArchive, permutation: tuple[int, ...], evaluation: Evaluation) -> None:
    # For one permutation, only thresholds at which suffix width improves can be
    # Pareto-relevant. Archive.add removes points dominated across permutations.
    last_width: int | None = None
    for threshold, width in enumerate(evaluation.suffix_widths):
        if width != last_width:
            archive.add(TorsoSolution(permutation, threshold, width))
            last_width = width


def initial_permutation(graph: Graph) -> tuple[int, ...]:
    """Low static-degree vertices first: a fast elimination-order baseline."""
    return tuple(sorted(range(graph.size), key=lambda vertex: (len(graph.adjacency[vertex]), vertex)))


def _neighbor(permutation: tuple[int, ...], rng: random.Random) -> tuple[int, ...]:
    candidate = list(permutation)
    first, second = rng.sample(range(len(candidate)), 2)
    if rng.random() < 0.7:
        candidate[first], candidate[second] = candidate[second], candidate[first]
    else:
        value = candidate.pop(first)
        candidate.insert(second, value)
    return tuple(candidate)


def _best_scalar_score(evaluation: Evaluation, weight: float) -> tuple[float, int]:
    n = len(evaluation.suffix_widths)
    # A fixed graph-dependent scale is essential: normalizing each candidate by
    # its own maximum would make scores from two permutations incomparable.
    width_scale = max(1, n - 1)
    scores = [
        weight * (threshold / max(1, n - 1))
        + (1.0 - weight) * (width / width_scale)
        for threshold, width in enumerate(evaluation.suffix_widths)
    ]
    threshold = min(range(n), key=lambda index: scores[index])
    return scores[threshold], threshold


@dataclass(frozen=True)
class SearchReport:
    solutions: tuple[TorsoSolution, ...]
    evaluations: int
    accepted_moves: int
    elapsed_seconds: float


def local_search(
    graph: Graph,
    iterations: int = 500,
    restarts: int = 4,
    seed: int = 0,
    archive_limit: int = 20,
) -> SearchReport:
    """Multi-start simulated annealing with randomized scalarizations.

    Different weights target different Pareto-front regions. Every evaluated
    permutation contributes all of its non-redundant threshold/width points to a
    global nondominated archive.
    """
    if iterations < 1 or restarts < 1:
        raise ValueError("iterations and restarts must be positive")
    start_time = perf_counter()
    rng = random.Random(seed)
    archive = ParetoArchive(archive_limit)
    evaluations = 0
    accepted = 0
    baseline = initial_permutation(graph)

    for restart in range(restarts):
        weight = (restart + 0.5) / restarts
        current = baseline if restart == 0 else tuple(rng.sample(range(graph.size), graph.size))
        current_evaluation = evaluate_permutation(graph, current)
        evaluations += 1
        add_permutation_front(archive, current, current_evaluation)
        current_score, _ = _best_scalar_score(current_evaluation, weight)

        for iteration in range(iterations):
            candidate = _neighbor(current, rng)
            candidate_evaluation = evaluate_permutation(graph, candidate)
            evaluations += 1
            add_permutation_front(archive, candidate, candidate_evaluation)
            candidate_score, _ = _best_scalar_score(candidate_evaluation, weight)
            temperature = max(1e-6, 1.0 - iteration / iterations)
            delta = candidate_score - current_score
            if delta <= 0 or rng.random() < math.exp(-delta / temperature):
                current = candidate
                current_evaluation = candidate_evaluation
                current_score = candidate_score
                accepted += 1

    return SearchReport(
        tuple(archive.solutions),
        evaluations,
        accepted,
        perf_counter() - start_time,
    )


def write_submission(
    solutions: tuple[TorsoSolution, ...],
    problem_id: str,
    output: str | Path,
) -> None:
    if len(solutions) > 20:
        raise ValueError("ESA accepts at most 20 decision vectors")
    data = [
        {
            "decisionVector": [solution.decision_vector for solution in solutions],
            "problem": problem_id,
            "challenge": "spoc-3-torso-decompositions",
        }
    ]
    Path(output).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

