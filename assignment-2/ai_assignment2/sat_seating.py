"""CNF/SAT encoding for the constrained 100-guest seating problem."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path
from typing import Iterable


@dataclass
class CNF:
    clauses: list[tuple[int, ...]]
    names: dict[int, str]

    def __init__(self) -> None:
        self.clauses = []
        self.names = {}

    @property
    def variable_count(self) -> int:
        return len(self.names)

    def new_variable(self, name: str) -> int:
        variable = len(self.names) + 1
        self.names[variable] = name
        return variable

    def add(self, *literals: int) -> None:
        if not literals:
            raise ValueError("an empty clause would make the formula UNSAT")
        self.clauses.append(tuple(literals))

    def at_most(self, literals: list[int], limit: int, prefix: str) -> None:
        """Sinz sequential-counter encoding of sum(literals) <= limit."""
        n = len(literals)
        if limit < 0:
            self.clauses.append(())
            return
        if limit >= n:
            return
        if limit == 0:
            for literal in literals:
                self.add(-literal)
            return

        # s[i,j] means at least j of literals[0:i+1] are true. Only forward
        # implications required by the at-most-k encoding are introduced.
        s: dict[tuple[int, int], int] = {}
        for i in range(n - 1):
            for j in range(1, limit + 1):
                s[i, j] = self.new_variable(f"{prefix}_s_{i + 1}_{j}")

        self.add(-literals[0], s[0, 1])
        for i in range(1, n - 1):
            self.add(-literals[i], s[i, 1])
            self.add(-s[i - 1, 1], s[i, 1])
            for j in range(2, limit + 1):
                self.add(-literals[i], -s[i - 1, j - 1], s[i, j])
                self.add(-s[i - 1, j], s[i, j])
        for i in range(1, n):
            self.add(-literals[i], -s[i - 1, limit])

    def at_least(self, literals: list[int], limit: int, prefix: str) -> None:
        # sum(x) >= k iff sum(not x) <= n-k.
        self.at_most([-literal for literal in literals], len(literals) - limit, prefix)

    def exactly(self, literals: list[int], amount: int, prefix: str) -> None:
        self.at_most(literals, amount, f"{prefix}_upper")
        self.at_least(literals, amount, f"{prefix}_lower")

    def to_dimacs(self) -> str:
        comments = [f"c {number} {name}" for number, name in self.names.items()]
        header = f"p cnf {self.variable_count} {len(self.clauses)}"
        body = [" ".join(map(str, clause)) + " 0" for clause in self.clauses]
        return "\n".join([*comments, header, *body, ""])


@dataclass(frozen=True)
class SeatingInstance:
    genders: tuple[str, ...]
    incompatible: tuple[tuple[int, int], ...]
    together: tuple[tuple[int, int], ...]
    table_count: int = 10
    capacity: int = 10
    max_gender_difference: int = 3

    def __post_init__(self) -> None:
        if len(self.genders) != self.table_count * self.capacity:
            raise ValueError("guest count must equal table_count * capacity")
        if any(gender not in {"M", "F"} for gender in self.genders):
            raise ValueError("every gender must be 'M' or 'F'")
        guest_count = len(self.genders)
        for a, b in (*self.incompatible, *self.together):
            if a == b or not (0 <= a < guest_count and 0 <= b < guest_count):
                raise ValueError("pair contains an invalid guest index")


@dataclass(frozen=True)
class SeatingEncoding:
    cnf: CNF
    seat_variable: tuple[tuple[int, ...], ...]

    def decode(self, true_variables: Iterable[int]) -> tuple[int, ...]:
        true_set = set(true_variables)
        return tuple(
            next(table for table, variable in enumerate(row) if variable in true_set)
            for row in self.seat_variable
        )


def build_cnf(instance: SeatingInstance) -> SeatingEncoding:
    cnf = CNF()
    guest_count = len(instance.genders)
    x = tuple(
        tuple(cnf.new_variable(f"x_guest_{guest + 1}_table_{table + 1}") for table in range(instance.table_count))
        for guest in range(guest_count)
    )

    # Exactly one table per guest.
    for guest, variables in enumerate(x):
        cnf.add(*variables)
        for left in range(instance.table_count):
            for right in range(left + 1, instance.table_count):
                cnf.add(-variables[left], -variables[right])

    # Exactly capacity guests at each table.
    for table in range(instance.table_count):
        variables = [x[guest][table] for guest in range(guest_count)]
        cnf.exactly(variables, instance.capacity, f"table_{table + 1}_capacity")

    # Incompatible pair: not both at any table.
    for first, second in instance.incompatible:
        for table in range(instance.table_count):
            cnf.add(-x[first][table], -x[second][table])

    # Together pair: membership variables are equivalent at every table.
    for first, second in instance.together:
        for table in range(instance.table_count):
            cnf.add(-x[first][table], x[second][table])
            cnf.add(x[first][table], -x[second][table])

    # |M-F| <= delta. Since M+F=capacity, derive lower/upper male count.
    delta = instance.max_gender_difference
    lower_male = ceil((instance.capacity - delta) / 2)
    upper_male = floor((instance.capacity + delta) / 2)
    for table in range(instance.table_count):
        male = [x[g][table] for g, gender in enumerate(instance.genders) if gender == "M"]
        female = [x[g][table] for g, gender in enumerate(instance.genders) if gender == "F"]
        cnf.at_most(male, upper_male, f"table_{table + 1}_male")
        cnf.at_most(female, instance.capacity - lower_male, f"table_{table + 1}_female")

    return SeatingEncoding(cnf, x)


def load_instance(path: str | Path) -> SeatingInstance:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return SeatingInstance(
        tuple(data["genders"]),
        tuple(tuple(pair) for pair in data.get("incompatible", [])),
        tuple(tuple(pair) for pair in data.get("together", [])),
        data.get("table_count", 10),
        data.get("capacity", 10),
        data.get("max_gender_difference", 3),
    )


def write_dimacs(instance: SeatingInstance, output: str | Path) -> SeatingEncoding:
    encoding = build_cnf(instance)
    Path(output).write_text(encoding.cnf.to_dimacs(), encoding="utf-8")
    return encoding

