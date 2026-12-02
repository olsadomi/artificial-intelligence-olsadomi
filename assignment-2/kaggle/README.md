# Kaggle GPU run — Torso Decompositions

The notebook `torso_neuroevolution.ipynb` is the reproducible cloud entry point.
It uses a hybrid algorithm:

1. a population of small neural networks scores every graph vertex;
2. PyTorch evaluates all networks in one CUDA batch and converts scores to
   permutations;
3. the exact sparse graph elimination runs on CPU and produces `(width,t)`;
4. evolutionary selection and Gaussian mutation improve the policies;
5. a nondominated archive retains at most 20 vectors and writes ESA JSON.

The split is technically important. Neural population inference is dense linear
algebra and benefits from a GPU. Exact elimination repeatedly changes sparse
neighborhoods and is sequential, so forcing that operation onto CUDA would add
memory traffic without making the algorithm better.

## Kaggle setup

1. Create a new Kaggle notebook.
2. Open **Notebook options → Accelerator → GPU** and select the available GPU.
3. Import `torso_neuroevolution.ipynb`, or copy its cells into the notebook.
4. Turn Internet on so the notebook can clone this repository and download ESA's
   public graph files.
5. Run the smoke configuration first. Confirm that CUDA is shown and that a
   submission JSON is generated.
6. Increase generations/population only after timing one generation.
7. Download the three JSON files from `/kaggle/working/outputs/`.

Kaggle sessions are finite. The notebook writes a policy checkpoint and a JSON
progress summary after every generation, so save useful outputs as a Kaggle
Notebook Version before the session ends.

## Leaderboard upload

ESA uses a separate leaderboard, not Kaggle's leaderboard. Kaggle supplies the
compute; the resulting JSON is uploaded at <https://optimise.esa.int/submit>.
Submit each instance separately with its matching problem id:

| Graph file | Problem id | Output |
|---|---|---|
| `easy.gr` | `small-graph` | `small-graph-submission.json` |
| `medium.gr` | `medium-graph` | `medium-graph-submission.json` |
| `hard.gr` | `large-graph` | `large-graph-submission.json` |

Do not claim a leaderboard position until ESA accepts the file and displays the
score. Login and final upload remain manual because they use your account.

