import json
import tempfile
import unittest
from pathlib import Path

from ai_assignment2.blocked_queens import HEURISTICS, astar, parse_asp_instance
from ai_assignment2.killer_sudoku import KillerSudokuSolver, load_puzzle
from ai_assignment2.sat_seating import SeatingInstance, build_cnf
from ai_assignment2.torso import (
    Graph,
    ParetoArchive,
    TorsoSolution,
    evaluate_permutation,
    leaderboard_hypervolume,
    local_search,
    write_submission,
)
from ai_assignment2.torso_dynamic import dynamic_order, dynamic_search

ROOT = Path(__file__).resolve().parents[1]


def dpll(clauses, assignment=None):
    """Tiny reference SAT solver used only for small encoding tests."""
    assignment = {} if assignment is None else assignment
    simplified = []
    for clause in clauses:
        if any(assignment.get(abs(lit)) == (lit > 0) for lit in clause):
            continue
        remaining = tuple(lit for lit in clause if abs(lit) not in assignment)
        if not remaining:
            return None
        simplified.append(remaining)
    if not simplified:
        return assignment
    unit = next((clause[0] for clause in simplified if len(clause) == 1), None)
    literal = unit if unit is not None else simplified[0][0]
    variable = abs(literal)
    for value in ((literal > 0), (literal < 0)):
        result = dpll(simplified, {**assignment, variable: value})
        if result is not None:
            return result
    return None


class BlockedQueensTests(unittest.TestCase):
    def test_all_heuristics_find_valid_benchmark_solution(self):
        problem = parse_asp_instance(
            "num(1). num(2). num(3). num(4). "
            "block(1,1). block(2,2). block(4,3)."
        )
        for name, heuristic in HEURISTICS.items():
            with self.subTest(name=name):
                result = astar(problem, heuristic)
                self.assertIsNotNone(result)
                self.assertTrue(problem.validate(result.solution))
                self.assertEqual(result.cost, 4)


class SeatingSATTests(unittest.TestCase):
    def test_small_formula_is_satisfiable_and_decodes(self):
        instance = SeatingInstance(
            genders=("M", "F", "M", "F"),
            incompatible=((0, 1),),
            together=((0, 2),),
            table_count=2,
            capacity=2,
            max_gender_difference=2,
        )
        encoding = build_cnf(instance)
        model = dpll(encoding.cnf.clauses)
        self.assertIsNotNone(model)
        true_variables = [var for var, value in model.items() if value]
        tables = encoding.decode(true_variables)
        self.assertEqual(tables[0], tables[2])
        self.assertNotEqual(tables[0], tables[1])
        self.assertEqual([tables.count(table) for table in range(2)], [2, 2])

    def test_conflicting_together_and_incompatible_is_unsat(self):
        instance = SeatingInstance(
            genders=("M", "F"),
            incompatible=((0, 1),),
            together=((0, 1),),
            table_count=1,
            capacity=2,
            max_gender_difference=2,
        )
        self.assertIsNone(dpll(build_cnf(instance).cnf.clauses))


class KillerSudokuTests(unittest.TestCase):
    def test_example_solves_and_validates(self):
        puzzle = load_puzzle(ROOT / "examples" / "killer_sudoku.json")
        solver = KillerSudokuSolver(puzzle)
        result = solver.solve()
        self.assertIsNotNone(result)
        self.assertTrue(solver.validate(result.board))


class TorsoTests(unittest.TestCase):
    def setUp(self):
        self.graph = Graph.from_edges(
            [(0,1),(0,2),(1,6),(2,8),(3,8),(3,9),(4,5),(4,6),(4,7)]
        )

    def test_published_example_has_torso_width_two(self):
        permutation = (0,1,2,4,5,3,6,8,9,7)
        evaluation = evaluate_permutation(self.graph, permutation)
        self.assertEqual(evaluation.width(6), 2)

    def test_archive_removes_dominated_points(self):
        archive = ParetoArchive()
        permutation = tuple(range(3))
        archive.add(TorsoSolution(permutation, 2, 2))
        archive.add(TorsoSolution(permutation, 1, 1))
        self.assertEqual([(s.threshold, s.width) for s in archive.solutions], [(1, 1)])

    def test_local_search_returns_valid_nondominated_solutions(self):
        report = local_search(self.graph, iterations=10, restarts=2, seed=7)
        self.assertTrue(report.solutions)
        for solution in report.solutions:
            self.assertEqual(set(solution.permutation), set(range(self.graph.size)))
            evaluation = evaluate_permutation(self.graph, solution.permutation)
            self.assertEqual(solution.width, evaluation.width(solution.threshold))

    def test_submission_uses_official_list_of_vectors_shape(self):
        solution = TorsoSolution(tuple(range(self.graph.size)), 6, 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "submission.json"
            write_submission((solution,), "small-graph", path)
            data = json.loads(path.read_text())
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["decisionVector"], [solution.decision_vector])
        self.assertEqual(data[0]["challenge"], "spoc-3-torso-decompositions")

    def test_hypervolume_matches_two_objective_rectangle_union(self):
        permutation = tuple(range(self.graph.size))
        solutions = [
            TorsoSolution(permutation, threshold=2, width=6),
            TorsoSolution(permutation, threshold=4, width=3),
        ]
        # Reference is (10,10): 4*8 + the extra strip 3*6.
        self.assertEqual(leaderboard_hypervolume(solutions), 50)

    def test_ordering_over_width_500_gets_official_penalty(self):
        graph = Graph.from_edges([(0, vertex) for vertex in range(1, 503)])
        evaluation = evaluate_permutation(graph, tuple(range(503)))
        self.assertEqual(set(evaluation.suffix_widths), {501})

    def test_dynamic_refinement_produces_valid_orderings(self):
        permutation, suffix, full_width = dynamic_order(self.graph, seed=3)
        self.assertEqual(set(permutation), set(range(self.graph.size)))
        evaluation = evaluate_permutation(self.graph, permutation)
        self.assertEqual(suffix, evaluation.suffix_widths)
        self.assertEqual(full_width, max(evaluation.outdegrees))
        report, runs = dynamic_search(self.graph, runs=3, seed=7)
        self.assertTrue(report.solutions)
        self.assertEqual(len(runs), 3)


if __name__ == "__main__":
    unittest.main()

