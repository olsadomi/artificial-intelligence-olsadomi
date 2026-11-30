"""Killer Sudoku as a constraint-satisfaction problem (CSP)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

Cell = tuple[int, int]
Board = tuple[int, ...]
DIGITS = frozenset(range(1, 10))


@dataclass(frozen=True)
class Cage:
    target: int
    cells: tuple[Cell, ...]


@dataclass(frozen=True)
class KillerSudoku:
    cages: tuple[Cage, ...]
    givens: Board = (0,) * 81

    def __post_init__(self) -> None:
        if len(self.givens) != 81 or any(not 0 <= value <= 9 for value in self.givens):
            raise ValueError("givens must contain 81 values in 0..9")
        all_cells = [cell for cage in self.cages for cell in cage.cells]
        if len(all_cells) != 81 or set(all_cells) != {
            (row, column) for row in range(9) for column in range(9)
        }:
            raise ValueError("cages must partition all 81 cells exactly once")
        for cage in self.cages:
            if not cage.cells or not (1 <= cage.target <= 45):
                raise ValueError("every cage needs cells and a valid target")
            if any(not (0 <= row < 9 and 0 <= column < 9) for row, column in cage.cells):
                raise ValueError("cage cell is outside the board")


@dataclass(frozen=True)
class CSPResult:
    board: Board
    assignments: int
    backtracks: int


class KillerSudokuSolver:
    def __init__(self, puzzle: KillerSudoku):
        self.puzzle = puzzle
        self.cell_to_cage = {
            row * 9 + column: cage
            for cage in puzzle.cages
            for row, column in cage.cells
        }
        self.assignments = 0
        self.backtracks = 0

    @staticmethod
    def _unit_values(board: list[int], index: int) -> set[int]:
        row, column = divmod(index, 9)
        values = set(board[row * 9 : row * 9 + 9])
        values.update(board[column + 9 * r] for r in range(9))
        box_row, box_column = 3 * (row // 3), 3 * (column // 3)
        values.update(
            board[(box_row + dr) * 9 + box_column + dc]
            for dr in range(3)
            for dc in range(3)
        )
        values.discard(0)
        return values

    def _cage_allows(self, board: list[int], index: int, value: int) -> bool:
        cage = self.cell_to_cage[index]
        indices = [row * 9 + column for row, column in cage.cells]
        existing = [board[cell] for cell in indices if board[cell] != 0 and cell != index]
        if value in existing:  # Killer Sudoku cage AllDifferent constraint
            return False
        current_sum = sum(existing) + value
        remaining = sum(board[cell] == 0 and cell != index for cell in indices)
        if remaining == 0:
            return current_sum == cage.target
        available = sorted(DIGITS - set(existing) - {value})
        if len(available) < remaining:
            return False
        minimum = current_sum + sum(available[:remaining])
        maximum = current_sum + sum(available[-remaining:])
        return minimum <= cage.target <= maximum

    def candidates(self, board: list[int], index: int) -> tuple[int, ...]:
        if board[index] != 0:
            return (board[index],)
        forbidden = self._unit_values(board, index)
        return tuple(
            value
            for value in range(1, 10)
            if value not in forbidden and self._cage_allows(board, index, value)
        )

    def _initially_consistent(self, board: list[int]) -> bool:
        for index, value in enumerate(board):
            if value:
                board[index] = 0
                valid = value in self.candidates(board, index)
                board[index] = value
                if not valid:
                    return False
        return True

    def _select_unassigned(self, board: list[int]) -> tuple[int, tuple[int, ...]] | None:
        choices = [
            (len(domain), index, domain)
            for index, value in enumerate(board)
            if value == 0
            for domain in (self.candidates(board, index),)
        ]
        if not choices:
            return None
        _, index, domain = min(choices)  # MRV, then deterministic cell index
        return index, domain

    def _order_values(self, board: list[int], index: int, domain: tuple[int, ...]) -> list[int]:
        """Least-constraining-value ordering over row/column/box peers."""
        row, column = divmod(index, 9)
        peers = {
            row * 9 + c for c in range(9)
        } | {
            r * 9 + column for r in range(9)
        } | {
            (3 * (row // 3) + dr) * 9 + 3 * (column // 3) + dc
            for dr in range(3)
            for dc in range(3)
        }
        peers.discard(index)
        return sorted(
            domain,
            key=lambda value: sum(
                value in self.candidates(board, peer)
                for peer in peers
                if board[peer] == 0
            ),
        )

    def _forward_check(self, board: list[int]) -> bool:
        return all(board[index] != 0 or self.candidates(board, index) for index in range(81))

    def _backtrack(self, board: list[int]) -> bool:
        selected = self._select_unassigned(board)
        if selected is None:
            return self.validate(tuple(board))
        index, domain = selected
        if not domain:
            self.backtracks += 1
            return False
        for value in self._order_values(board, index, domain):
            board[index] = value
            self.assignments += 1
            if self._forward_check(board) and self._backtrack(board):
                return True
            board[index] = 0
        self.backtracks += 1
        return False

    def solve(self) -> CSPResult | None:
        board = list(self.puzzle.givens)
        if not self._initially_consistent(board):
            return None
        if self._backtrack(board):
            return CSPResult(tuple(board), self.assignments, self.backtracks)
        return None

    def validate(self, board: Board) -> bool:
        target = set(range(1, 10))
        if len(board) != 81:
            return False
        if any(set(board[row * 9 : row * 9 + 9]) != target for row in range(9)):
            return False
        if any({board[column + 9 * row] for row in range(9)} != target for column in range(9)):
            return False
        for box_row in (0, 3, 6):
            for box_column in (0, 3, 6):
                if {
                    board[(box_row + dr) * 9 + box_column + dc]
                    for dr in range(3)
                    for dc in range(3)
                } != target:
                    return False
        for cage in self.puzzle.cages:
            values = [board[row * 9 + column] for row, column in cage.cells]
            if sum(values) != cage.target or len(values) != len(set(values)):
                return False
        return True


def load_puzzle(path: str | Path) -> KillerSudoku:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cages = tuple(
        Cage(item["sum"], tuple(tuple(cell) for cell in item["cells"]))
        for item in data["cages"]
    )
    givens = tuple(data.get("givens", [0] * 81))
    return KillerSudoku(cages, givens)


def format_board(board: Board) -> str:
    lines = []
    for row in range(9):
        values = board[row * 9 : (row + 1) * 9]
        lines.append(
            " ".join(str(value) for value in values[:3])
            + " | "
            + " ".join(str(value) for value in values[3:6])
            + " | "
            + " ".join(str(value) for value in values[6:])
        )
        if row in (2, 5):
            lines.append("------+-------+------")
    return "\n".join(lines)

