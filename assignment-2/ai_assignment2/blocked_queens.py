"""Blocked N-Queens solved with A* and multiple heuristic strategies."""

from __future__ import annotations

import heapq
import re
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from time import perf_counter
from typing import Callable

# A state has one entry per row: -1 means unassigned, otherwise the queen column.
State = tuple[int, ...]
Heuristic = Callable[[State, "BlockedQueensProblem"], float]


@dataclass(frozen=True)
class BlockedQueensProblem:
    size: int
    blocked: frozenset[tuple[int, int]] = frozenset()

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError("board size must be positive")
        if any(not (0 <= r < self.size and 0 <= c < self.size) for r, c in self.blocked):
            raise ValueError("blocked square is outside the board")

    @property
    def initial(self) -> State:
        return (-1,) * self.size

    def legal_columns(self, state: State, row: int) -> tuple[int, ...]:
        used_columns = {column for column in state if column >= 0}
        result = []
        for column in range(self.size):
            if (row, column) in self.blocked or column in used_columns:
                continue
            if any(
                other_column >= 0 and abs(row - other_row) == abs(column - other_column)
                for other_row, other_column in enumerate(state)
            ):
                continue
            result.append(column)
        return tuple(result)

    def select_row(self, state: State) -> tuple[int, tuple[int, ...]] | None:
        """MRV variable ordering: choose the unassigned row with fewest values."""
        choices = [
            (len(columns), row, columns)
            for row in range(self.size)
            if state[row] < 0
            for columns in (self.legal_columns(state, row),)
        ]
        if not choices:
            return None
        _, row, columns = min(choices)
        return row, columns

    def successors(self, state: State) -> tuple[tuple[str, State], ...]:
        selected = self.select_row(state)
        if selected is None:
            return ()
        row, columns = selected
        children = []
        for column in columns:
            child = list(state)
            child[row] = column
            children.append((f"queen({row + 1},{column + 1})", tuple(child)))
        return tuple(children)

    def is_goal(self, state: State) -> bool:
        return all(column >= 0 for column in state)

    def validate(self, state: State) -> bool:
        if len(state) != self.size or not self.is_goal(state):
            return False
        if len(set(state)) != self.size:
            return False
        for row, column in enumerate(state):
            if (row, column) in self.blocked:
                return False
            for other_row in range(row):
                if abs(row - other_row) == abs(column - state[other_row]):
                    return False
        return True


def h_zero(state: State, problem: BlockedQueensProblem) -> float:
    """Admissible baseline: A* becomes uniform-cost search."""
    return 0.0


def h_remaining(state: State, problem: BlockedQueensProblem) -> float:
    """Admissible exact remaining action cost: one action per unassigned row."""
    return float(state.count(-1))


def h_freedom(state: State, problem: BlockedQueensProblem) -> float:
    """Admissible, differentiating lower bound based on remaining flexibility.

    Every solution needs r actions. Subtracting a value in [0, r] keeps the
    estimate <= r, so it cannot overestimate. More constrained states receive a
    larger estimate and are explored later by A*.
    """
    remaining = state.count(-1)
    if remaining == 0:
        return 0.0
    domains = [
        len(problem.legal_columns(state, row))
        for row, column in enumerate(state)
        if column < 0
    ]
    if not domains or min(domains) == 0:
        return float(remaining)
    flexibility = min(remaining, sum(domains) / max(1, problem.size))
    return max(0.0, remaining - flexibility)


def h_pressure(state: State, problem: BlockedQueensProblem) -> float:
    """Aggressive non-admissible heuristic penalizing constrained domains."""
    remaining = state.count(-1)
    domains = [
        len(problem.legal_columns(state, row))
        for row, column in enumerate(state)
        if column < 0
    ]
    if any(size == 0 for size in domains):
        return float("inf")
    return float(remaining + sum(1.0 / size for size in domains))


HEURISTICS: dict[str, Heuristic] = {
    "zero": h_zero,
    "remaining": h_remaining,
    "freedom": h_freedom,
    "pressure": h_pressure,
}


@dataclass(frozen=True)
class AStarResult:
    solution: State
    actions: tuple[str, ...]
    cost: int
    expanded: int
    generated: int
    elapsed_seconds: float


def astar(problem: BlockedQueensProblem, heuristic: Heuristic = h_remaining) -> AStarResult | None:
    start_time = perf_counter()
    initial = problem.initial
    serial = count()
    frontier: list[tuple[float, int, int, State]] = [
        (heuristic(initial, problem), 0, next(serial), initial)
    ]
    best_g: dict[State, int] = {initial: 0}
    parent: dict[State, tuple[State, str] | None] = {initial: None}
    expanded = 0
    generated = 1

    while frontier:
        _, g, _, state = heapq.heappop(frontier)
        if g != best_g.get(state):
            continue
        expanded += 1
        if problem.is_goal(state):
            actions: list[str] = []
            cursor = state
            while parent[cursor] is not None:
                previous, action = parent[cursor]  # type: ignore[misc]
                actions.append(action)
                cursor = previous
            assert problem.validate(state)
            return AStarResult(
                state,
                tuple(reversed(actions)),
                g,
                expanded,
                generated,
                perf_counter() - start_time,
            )
        for action, child in problem.successors(state):
            child_g = g + 1
            if child_g < best_g.get(child, 10**18):
                estimate = heuristic(child, problem)
                if estimate == float("inf"):
                    continue
                best_g[child] = child_g
                parent[child] = (state, action)
                heapq.heappush(
                    frontier, (child_g + estimate, child_g, next(serial), child)
                )
                generated += 1
    return None


def parse_asp_instance(text: str) -> BlockedQueensProblem:
    """Parse the benchmark's num(i). and block(i,j). format (1-based input)."""
    numbers = [int(value) for value in re.findall(r"num\s*\(\s*(\d+)\s*\)\s*\.", text)]
    if not numbers:
        raise ValueError("instance contains no num(i). facts")
    size = max(numbers)
    blocked = frozenset(
        (int(row) - 1, int(column) - 1)
        for row, column in re.findall(
            r"block\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*\.", text
        )
    )
    return BlockedQueensProblem(size, blocked)


def load_asp_instance(path: str | Path) -> BlockedQueensProblem:
    return parse_asp_instance(Path(path).read_text(encoding="utf-8"))


def format_solution(state: State) -> str:
    return "\n".join(f"queen({row + 1},{column + 1})." for row, column in enumerate(state))


def benchmark(problem: BlockedQueensProblem) -> dict[str, AStarResult | None]:
    return {name: astar(problem, heuristic) for name, heuristic in HEURISTICS.items()}

