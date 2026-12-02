"""GPU-assisted neuroevolution for ESA's Torso Decompositions challenge.

The neural policy maps inexpensive graph features to one priority per vertex.
PyTorch evaluates a whole population of policies on CUDA in one batch.  The
resulting permutations are then checked by the exact, sparse CPU evaluator from
``torso.py``.  This split is deliberate: graph elimination is sequential and
irregular, whereas neural population inference is dense and GPU-friendly.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from .torso import (
    Graph,
    ParetoArchive,
    SearchReport,
    add_permutation_front,
    evaluate_permutation,
    leaderboard_hypervolume,
    write_submission,
)


FEATURE_NAMES = (
    "degree",
    "mean_neighbor_degree",
    "min_neighbor_degree",
    "max_neighbor_degree",
    "local_density",
    "two_hop_reach",
)


def graph_features(graph: Graph) -> list[list[float]]:
    """Build normalized, permutation-invariant features for every vertex."""
    n = graph.size
    degrees = [len(neighbors) for neighbors in graph.adjacency]
    scale = max(1, max(degrees))
    features: list[list[float]] = []
    for vertex, neighbors in enumerate(graph.adjacency):
        neighbor_degrees = [degrees[item] for item in neighbors]
        degree = degrees[vertex]
        links = 0
        neighbor_set = set(neighbors)
        for item in neighbors:
            links += len(neighbor_set.intersection(graph.adjacency[item]))
        links //= 2
        possible = degree * (degree - 1) // 2
        two_hop = set(neighbors)
        for item in neighbors:
            two_hop.update(graph.adjacency[item])
        two_hop.discard(vertex)
        features.append(
            [
                degree / scale,
                (sum(neighbor_degrees) / max(1, degree)) / scale,
                min(neighbor_degrees, default=0) / scale,
                max(neighbor_degrees, default=0) / scale,
                links / max(1, possible),
                len(two_hop) / max(1, n - 1),
            ]
        )
    return features


def _imports() -> tuple[Any, Any]:
    try:
        import numpy as np
        import torch
    except ImportError as error:
        raise RuntimeError(
            "Neuroevolution needs numpy and torch. On Kaggle they are preinstalled; "
            "locally run: python3 -m pip install numpy torch"
        ) from error
    return np, torch


def _scalar_score(evaluation: Any, preference: float) -> float:
    """Best normalized weighted objective available from one permutation."""
    n = len(evaluation.suffix_widths)
    return min(
        preference * (threshold / max(1, n - 1))
        + (1.0 - preference) * (width / max(1, n - 1))
        for threshold, width in enumerate(evaluation.suffix_widths)
    )


@dataclass(frozen=True)
class Generation:
    index: int
    best_scalar_score: float
    archive_size: int
    hypervolume: int
    elapsed_seconds: float


@dataclass(frozen=True)
class NeuroevolutionReport:
    search: SearchReport
    history: tuple[Generation, ...]
    device: str
    seed: int


def neuroevolution_search(
    graph: Graph,
    generations: int = 40,
    population_size: int = 48,
    elite_size: int = 8,
    mutation_sigma: float = 0.18,
    seed: int = 42,
    device: str | None = None,
    checkpoint: str | Path | None = None,
) -> NeuroevolutionReport:
    """Evolve CUDA-batched neural ordering policies.

    A genome is a tiny two-layer MLP.  Each individual is assigned a different
    scalarization preference, which makes the population explore different
    regions of the Pareto front.  Elites survive and generate Gaussian-mutated
    offspring.  All exactly evaluated permutations update one global archive.
    """
    if generations < 1 or population_size < 2:
        raise ValueError("generations must be positive and population_size at least two")
    if not 1 <= elite_size < population_size:
        raise ValueError("elite_size must be between one and population_size - 1")

    np, torch = _imports()
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    compute = torch.device(selected_device)
    feature_tensor = torch.tensor(graph_features(graph), dtype=torch.float32, device=compute)
    feature_count = feature_tensor.shape[1]
    hidden = 12

    # Population tensors are the genomes.  Individual zero starts close to a
    # low-degree policy, a strong and easy-to-explain graph-ordering baseline.
    w1 = torch.randn(population_size, feature_count, hidden, device=compute) * 0.35
    b1 = torch.zeros(population_size, hidden, device=compute)
    w2 = torch.randn(population_size, hidden, device=compute) * 0.35
    b2 = torch.zeros(population_size, device=compute)
    w1[0].zero_()
    w1[0, 0, 0] = 1.0
    w2[0].zero_()
    w2[0, 0] = 1.0

    archive = ParetoArchive(limit=20)
    history: list[Generation] = []
    evaluations = 0
    start = perf_counter()
    preferences = torch.linspace(0.08, 0.92, population_size, device=compute)

    # Preserve a deterministic low-degree solution.  It is especially important
    # on the hard graph: random priority noise can push an otherwise legal full
    # ordering above ESA's width-500 limit.
    baseline = tuple(sorted(range(graph.size), key=lambda v: (len(graph.adjacency[v]), v)))
    baseline_evaluation = evaluate_permutation(graph, baseline)
    add_permutation_front(archive, baseline, baseline_evaluation)
    evaluations += 1

    for generation in range(generations):
        # [population, vertices, hidden] -> [population, vertices]
        hidden_values = torch.tanh(torch.einsum("vf,pfh->pvh", feature_tensor, w1) + b1[:, None, :])
        priorities = torch.einsum("pvh,ph->pv", hidden_values, w2) + b2[:, None]
        # Decaying noise produces order diversity without invalid permutations.
        noise_scale = 0.08 * (1.0 - generation / max(1, generations))
        noise = torch.randn_like(priorities)
        noise[0].zero_()  # keep the seeded low-degree neural policy unperturbed
        priorities = priorities + noise_scale * noise
        permutations = torch.argsort(priorities, dim=1).cpu().tolist()

        scalar_scores: list[float] = []
        for index, values in enumerate(permutations):
            permutation = tuple(int(value) for value in values)
            evaluation = evaluate_permutation(graph, permutation)
            evaluations += 1
            add_permutation_front(archive, permutation, evaluation)
            scalar_scores.append(_scalar_score(evaluation, float(preferences[index].item())))

        ranking = torch.tensor(scalar_scores, device=compute).argsort()[:elite_size]
        history.append(
            Generation(
                generation,
                min(scalar_scores),
                len(archive.solutions),
                leaderboard_hypervolume(archive.solutions),
                perf_counter() - start,
            )
        )

        def reproduce(tensor: Any) -> Any:
            elites = tensor[ranking].clone()
            parent_indices = torch.arange(population_size, device=compute) % elite_size
            children = elites[parent_indices].clone()
            children[elite_size:] += mutation_sigma * torch.randn_like(children[elite_size:])
            return children

        w1, b1, w2, b2 = map(reproduce, (w1, b1, w2, b2))

        if checkpoint is not None:
            checkpoint_path = Path(checkpoint)
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "generation": generation,
                    "seed": seed,
                    "feature_names": FEATURE_NAMES,
                    "w1": w1.detach().cpu(),
                    "b1": b1.detach().cpu(),
                    "w2": w2.detach().cpu(),
                    "b2": b2.detach().cpu(),
                },
                checkpoint_path,
            )

    elapsed = perf_counter() - start
    search = SearchReport(tuple(archive.solutions), evaluations, 0, elapsed)
    return NeuroevolutionReport(search, tuple(history), selected_device, seed)


def write_run_summary(report: NeuroevolutionReport, output: str | Path) -> None:
    """Write reproducibility and progress metadata beside a submission."""
    data = {
        "algorithm": "GPU-batched neural priority evolution + exact CPU evaluation",
        "device": report.device,
        "seed": report.seed,
        "evaluations": report.search.evaluations,
        "elapsed_seconds": report.search.elapsed_seconds,
        "pareto_points": len(report.search.solutions),
        "hypervolume": leaderboard_hypervolume(report.search.solutions),
        "leaderboard_score": -leaderboard_hypervolume(report.search.solutions),
        "history": [item.__dict__ for item in report.history],
    }
    Path(output).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


__all__ = [
    "FEATURE_NAMES",
    "Generation",
    "NeuroevolutionReport",
    "graph_features",
    "neuroevolution_search",
    "write_run_summary",
    "write_submission",
]
