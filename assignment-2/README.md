# Assignment 2 — Informed Search, SAT, CSP, and Metaheuristics

This directory implements every requirement in
[`Detyra2.md`](https://github.com/adrianymeri/Artificial-Intelligence-2026/blob/main/Detyra2.md).
The implementation uses only Python's standard library. Python 3.10+ is required.

## Quick start

Run commands from this `assignment-2` directory:

```bash
python3 -m ai_assignment2.cli queens examples/blocked_queens.asp --compare
python3 -m ai_assignment2.cli sat examples/seating.json --output seating.cnf
python3 -m ai_assignment2.cli killer examples/killer_sudoku.json
python3 -m ai_assignment2.cli torso examples/torso_small.gr --iterations 100 --restarts 4
python3 -m unittest discover -v
```

## 1. Blocked N-Queens with A*

The [benchmark definition](https://dtai.cs.kuleuven.be/events/ASP-competition/Benchmarks/BlockedQueens.shtml)
requires one queen in every row and column, no shared diagonal, and no queen on a
blocked square.

### Model

- **Variable:** `Q_r`, the column of the queen in row `r`.
- **Domain:** `{0,...,N-1} \ blocked_columns(r)`.
- **State:** an immutable `N`-tuple; `-1` means that row is unassigned.
- **Action:** assign one legal `(row,column)` queen.
- **Cost:** one per queen placement, so every solution costs `N`.
- **Goal:** all rows assigned and all constraints satisfied.

Constraints are `Q_r != Q_s` and `|r-s| != |Q_r-Q_s|` for every pair of rows,
plus `(r,Q_r)` not blocked. Successor generation uses **MRV**: it assigns the row
with the fewest legal columns first. This is variable ordering, separate from A*'s
heuristic.

### A* implementation

The priority is:

```text
f(state) = g(state) + h(state)
```

`g` is the number of queens placed. A heap is the open set, `best_g` suppresses
inferior repeated states, and parent links reconstruct the solution.

### Four heuristic variants

| Name | Definition | Admissible? | Purpose |
|---|---|---:|---|
| `zero` | `0` | Yes | Uniform-cost baseline |
| `remaining` | number of unassigned rows | Yes, exact | Exact remaining action count |
| `freedom` | `remaining - bounded flexibility` | Yes | Favors states with more legal freedom |
| `pressure` | `remaining + sum(1/domain_size)` | No | Aggressively penalizes constrained states |

`remaining` is admissible because every action places exactly one queen, so `r`
unassigned rows require exactly `r` further actions. It does not distinguish states
at the same depth because `g+h=N`. The proposed differentiating admissible heuristic
is `freedom`: it is always between zero and `remaining`, so it never overestimates
the true remaining cost. `pressure` can be faster but provides no optimality proof.

On the supplied four-queen benchmark, the current deterministic run gives:

```text
zero       expanded=11  generated=11
remaining  expanded=11  generated=11
freedom    expanded=11  generated=11
pressure   expanded=5   generated=7
```

This tiny instance shows the speed/admissibility trade-off, but larger benchmark
sets are needed for a statistically meaningful comparison.

Input uses the official 1-based ASP facts:

```text
num(1). num(2). ... num(N).
block(1,1). block(2,2).
```

Output is emitted as `queen(row,column).` facts.

## 2. SAT formula for guest seating

There are 100 guests, 10 tables, and 10 seats per table. The program constructs a
real CNF formula and writes standard DIMACS, ready for a SAT solver such as Kissat,
CaDiCaL, MiniSat, or Glucose.

### Boolean variables

```text
x[g,t] = true iff guest g sits at table t
```

There are `100 × 10 = 1000` primary variables. Additional auxiliary variables are
introduced by polynomial-size sequential counters.

### Clauses

**Exactly one table per guest** consists of:

```text
(x[g,1] OR ... OR x[g,10])
(NOT x[g,t] OR NOT x[g,u]) for every t < u
```

**Exactly ten guests per table** is the cardinality constraint:

```text
sum_g x[g,t] = 10
```

It is encoded with Sinz sequential counters rather than exponentially many
combinations.

For an incompatible pair `(a,b)`, every table receives:

```text
NOT x[a,t] OR NOT x[b,t]
```

For a pair that must sit together, their table-membership variables are equivalent:

```text
(NOT x[a,t] OR x[b,t]) AND (x[a,t] OR NOT x[b,t])
```

### Gender balance

Let `M_t` and `F_t` be male/female counts at table `t`. The constraint is:

```text
|M_t - F_t| <= 3
M_t + F_t = 10
```

Because the table size is even, this means `M_t` and `F_t` are each in `{4,5,6}`.
The encoder adds `M_t <= 6` and `F_t <= 6` sequential counters. The implementation
derives the general integer bounds for any capacity and difference limit.

Guest indices in JSON are zero-based. The generated DIMACS includes `c` comment
lines mapping every variable number to a readable name. The 100-guest example
currently produces 105,880 variables (including counter auxiliaries) and 215,250
clauses.

## 3. Killer Sudoku as a CSP

[Killer Sudoku](https://sudoku.com/killer) adds cages to normal Sudoku: cage values
must reach the printed sum and cannot repeat.

### CSP model

- **Variables:** 81 cells `X[r,c]`.
- **Domain:** `{1,...,9}`.
- **Row constraints:** `AllDifferent` for each row.
- **Column constraints:** `AllDifferent` for each column.
- **Box constraints:** `AllDifferent` for each 3×3 box.
- **Cage constraints:** `AllDifferent(cage)` and `sum(cage)=target`.
- **Optional givens:** singleton cell domains.

The solver uses recursive backtracking with:

1. **MRV** — choose the cell with the smallest remaining domain.
2. **Least-constraining value** — try the value removing the fewest peer choices.
3. **Forward checking** — reject an assignment if any empty cell loses its domain.
4. **Cage bounds** — compare the remaining target with the smallest/largest possible
   distinct unused digits before a cage is complete.

The example JSON uses zero-based `[row,column]` cage coordinates. Cages must form an
exact partition of all 81 cells; malformed inputs are rejected. A solution is
independently validated against every row, column, box, cage sum, and cage
distinctness constraint.

## 4. Torso Decompositions with metaheuristic local search

The exact [ESA SpOC 3 challenge](https://optimise.esa.int/challenge/spoc-3-torso-decompositions/About)
uses an undirected graph and decision vector:

```text
x = [p_1, p_2, ..., p_n, t]
```

`p` must be a permutation of `{0,...,n-1}` and `t` is a threshold. Edges point from
earlier to later vertices. During elimination, all later neighbors of the current
vertex are joined by fill edges. The last `n-t` vertices form the torso.

### Exact evaluator

For each permutation position, the evaluator:

1. Collects later neighbors.
2. Records their count as the filled outdegree.
3. Makes those later neighbors a clique.
4. Computes suffix maxima, so `width(t)` is available for every threshold.

The implementation also mirrors ESA's full-ordering safety rule: if any
elimination degree exceeds `500`, the decision vector receives width `501`
regardless of its threshold.

The official ten-node example is tested and returns width `2` at threshold `6`.

### Multiobjective formulation

Both objectives are minimized:

```text
f_1 = t                         (equivalent to maximizing torso size n-t)
f_2 = maximum filled outdegree among positions t,...,n-1
```

Solution `A` dominates `B` when it is no worse in both objectives and strictly
better in at least one. A nondominated archive stores up to 20 trade-off solutions,
matching the challenge submission limit.

### Metaheuristic

The solver uses multi-start simulated annealing:

- Initial baseline orders vertices by static degree.
- Neighborhood moves swap two vertices or relocate one vertex.
- Each restart uses a different random weighted scalarization of `(t,width)` to
  target a different part of the Pareto frontier.
- Worse moves may be accepted with probability `exp(-delta/temperature)` to escape
  local optima.
- Every evaluated permutation contributes its nondominated threshold/width points
  to the global Pareto archive.

The seed makes runs reproducible. More iterations and restarts generally improve
the approximation but cost more time. The output JSON uses ESA's exact structure:
one submission object whose `decisionVector` field contains up to 20 vectors.

### Kaggle GPU and neuroevolution

The simulated-annealing command above remains the small, dependency-free baseline.
For the leaderboard experiment, [`kaggle/torso_neuroevolution.ipynb`](kaggle/torso_neuroevolution.ipynb)
implements a hybrid neuroevolutionary method:

- six normalized graph features describe each vertex;
- a population of small neural priority functions maps features to ordering scores;
- PyTorch evaluates the full policy population in CUDA batches;
- sorting each score vector always produces a valid permutation;
- the exact graph elimination evaluates those permutations on CPU;
- selection plus Gaussian weight mutation evolves the next population;
- different scalarization preferences explore different Pareto-front regions;
- a global archive keeps at most 20 nondominated solutions.

After neuroevolution, `torso_dynamic.py` performs adaptive randomized
minimum-degree/minimum-fill refinement. Unlike static neural priorities, it
recalculates vertex degree and the number of required fill edges after every
elimination. The final submission is the nondominated union of neural and
adaptive candidates.

The CPU/GPU split is intentional. Neural inference is dense matrix arithmetic and
fits CUDA. Exact fill-edge elimination is a sequential sparse graph mutation, so
it is verified on CPU instead of pretending that enabling a GPU automatically
makes that step faster.

ESA ranks the submitted objective points `(width, threshold)` using hypervolume
with reference point `(n,n)`. `leaderboard_hypervolume()` reproduces the positive
hypervolume; the number displayed by ESA is its negative. Kaggle provides compute,
but the JSON files are uploaded to ESA's Optimise portal—not to a Kaggle
competition. See [`kaggle/README.md`](kaggle/README.md) for the complete procedure.

### Experimental results

Each graph submission contains the maximum permitted **20 decision vectors**. A
decision vector has the form:

```text
[p_1, p_2, ..., p_n, t]
```

The first `n` values are a permutation of all graph vertices and `t` is the torso
threshold. ESA converts every decision vector into an objective point `(width,t)`
and scores the hypervolume covered by the complete set of 20 points. Consequently,
the leaderboard score is not produced by one vector in isolation.

The final experiment produced 60 vectors in total:

| Instance | Decision vectors | Local hypervolume | ESA leaderboard score |
|---|---:|---:|---:|
| Small | 20 | 1,820,244 | -1,820,244 |
| Medium | 20 | 1,645,417 | -1,645,417 |
| Large | 20 | 4,793,347 | -4,793,347 |

ESA minimizes the displayed score, so a more negative leaderboard value is
better. The JSON submission files contain the complete permutations and thresholds;
they are generated experiment artifacts rather than source code and are therefore
not stored in this repository.

Download the official graphs when needed:

```bash
curl -O https://api.optimize.esa.int/data/spoc3/torso/easy.gr
curl -O https://api.optimize.esa.int/data/spoc3/torso/medium.gr
curl -O https://api.optimize.esa.int/data/spoc3/torso/hard.gr
```

For example:

```bash
python3 -m ai_assignment2.cli torso easy.gr \
  --problem-id small-graph --iterations 500 --restarts 8 --seed 42 \
  --output torso-submission.json
```

## Structure

```text
ai_assignment2/blocked_queens.py  A*, parser, heuristics, benchmarking
ai_assignment2/sat_seating.py     CNF model and DIMACS writer
ai_assignment2/killer_sudoku.py   CSP solver and validator
ai_assignment2/torso.py           evaluator, Pareto archive, local search
ai_assignment2/torso_neuroevolution.py  GPU neural-policy evolution
ai_assignment2/torso_dynamic.py    adaptive min-degree/min-fill refinement
ai_assignment2/cli.py             command-line interface
examples/                         runnable representative inputs
kaggle/                           GPU notebook and leaderboard instructions
tests/                            semantic correctness tests
```

