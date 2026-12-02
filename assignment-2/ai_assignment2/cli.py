"""Command-line interface for Assignment 2."""

from __future__ import annotations

import argparse
from .blocked_queens import HEURISTICS, astar, benchmark, format_solution, load_asp_instance
from .killer_sudoku import KillerSudokuSolver, format_board, load_puzzle
from .sat_seating import load_instance, write_dimacs
from .torso import load_graph, local_search, write_submission


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI Assignment 2 implementations")
    commands = parser.add_subparsers(dest="command", required=True)

    queens = commands.add_parser("queens", help="solve Blocked N-Queens with A*")
    queens.add_argument("instance")
    queens.add_argument("--heuristic", choices=HEURISTICS, default="remaining")
    queens.add_argument("--compare", action="store_true", help="benchmark every heuristic")

    sat = commands.add_parser("sat", help="write the seating SAT formula as DIMACS CNF")
    sat.add_argument("instance")
    sat.add_argument("--output", default="seating.cnf")

    killer = commands.add_parser("killer", help="solve a Killer Sudoku CSP")
    killer.add_argument("instance")

    torso = commands.add_parser("torso", help="run Pareto metaheuristic local search")
    torso.add_argument("graph")
    torso.add_argument("--problem-id", default="small-graph")
    torso.add_argument("--iterations", type=int, default=100)
    torso.add_argument("--restarts", type=int, default=4)
    torso.add_argument("--seed", type=int, default=0)
    torso.add_argument("--output", default="torso-submission.json")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "queens":
        problem = load_asp_instance(args.instance)
        if args.compare:
            for name, result in benchmark(problem).items():
                if result is None:
                    print(f"{name:10s} no solution")
                else:
                    print(
                        f"{name:10s} expanded={result.expanded:<8d} "
                        f"generated={result.generated:<8d} time={result.elapsed_seconds:.6f}s"
                    )
        else:
            result = astar(problem, HEURISTICS[args.heuristic])
            if result is None:
                print("No solution")
            else:
                print(format_solution(result.solution))
                print(
                    f"cost={result.cost} expanded={result.expanded} "
                    f"generated={result.generated} time={result.elapsed_seconds:.6f}s"
                )
    elif args.command == "sat":
        encoding = write_dimacs(load_instance(args.instance), args.output)
        print(
            f"Wrote {encoding.cnf.variable_count} variables and "
            f"{len(encoding.cnf.clauses)} clauses to {args.output}"
        )
    elif args.command == "killer":
        solver = KillerSudokuSolver(load_puzzle(args.instance))
        result = solver.solve()
        if result is None:
            print("No solution")
        else:
            print(format_board(result.board))
            print(f"assignments={result.assignments} backtracks={result.backtracks}")
    elif args.command == "torso":
        graph = load_graph(args.graph)
        report = local_search(graph, args.iterations, args.restarts, args.seed)
        write_submission(report.solutions, args.problem_id, args.output)
        print(
            f"Pareto points={len(report.solutions)} evaluations={report.evaluations} "
            f"accepted={report.accepted_moves} time={report.elapsed_seconds:.3f}s"
        )
        for solution in report.solutions:
            print(
                f"threshold={solution.threshold} torso_size={solution.torso_size} "
                f"width={solution.width}"
            )
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

