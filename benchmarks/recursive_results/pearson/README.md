# Pearson correlation on the default and recursive branches

The default branch of Arslan8/PySR was `master` at `a306393`. The extension
was at `b34482a`. Each fit used the same 96 training, 48 selection and 128
test pairs. The held-out vector lengths (7 and 16) differ from the training
lengths (5, 8 and 12). The transformed test set uses the same underlying
pairs with inputs replaced by `3*a+9` and `0.4*b-7`. Both transformations
preserve Pearson correlation. The generator computes labels with NumPy.
Each arm receives the original variable-length vector inputs.

The ordinary arm instantiates the default branch's PySRRegressor through
the common TypeSpec adapter. It searches directly with sum, mean, square
root, addition, subtraction, multiplication, division and singleton
broadcasting. It receives no guesses or invented operators. The recursive
arm has the same primitive vocabulary and maximum expression size (48).
Its data-driven proposal search supplies guesses to four PySR stages.
Both arms use the same serial population settings and complete-model
selection criterion: validation MSE divided by the mean squared validation
target, plus 0.001 times model-plus-library description length. The runner
cross-checks the imported PySR source path. JSON files include the checkout
commit, versions, split hashes, selected expressions and evaluation counts.

The ordinary arm runs a single uninterrupted search for either 40 or 80
iterations. The recursive arm spends 40 total iterations, plus its measured
proposal work. The deterministic proposals-only arm returns the best of
the training-generated shortlist under the same validation objective. Fit
time includes model selection and excludes process imports and held-out
scoring. Each arm runs in a separate process. Seed 0 pays Julia first-fit
compilation costs and seed 1 runs warm. Wall times depend on the machine.
The two search seeds share the same dataset. This comparison assesses a
single supervised discovery task.

## Observed results

| Arm | Seed | PySR evaluations | Proposal evaluations | Fit seconds | Test RMSE | Shifted RMSE | Description length |
|---|---:|---:|---:|---:|---:|---:|---:|
| master-40 | 0 | 9675 | 0 | 22.51 | 0.527 | 7.42 | 13 |
| master-40 | 1 | 9446 | 0 | 1.77 | 0.624 | 0.624 | 4 |
| master-80 | 0 | 19504 | 0 | 24.07 | 0.527 | 7.42 | 13 |
| master-80 | 1 | 19303 | 0 | 3.35 | 4.32 | 0.622 | 33 |
| recursive | 0 | 11882 | 1464 | 58.56 | 3.03e-16 | 1.44e-14 | 25 |
| recursive | 1 | 10707 | 1464 | 24.89 | 2.9e-16 | 1.39e-14 | 25 |
| proposals | 0 | 0 | 1464 | 0.11 | 1.21e-16 | 2.35e-16 | 34 |

The deterministic proposal stage already recovered Pearson correlation to
floating-point accuracy. PySR shortened its 34-node expression to 25 nodes.
On shifted inputs the shorter forms showed greater rounding error. The
ordinary searches missed the formula at both iteration budgets on these
two seeds. All selected expressions produced finite outputs on all test pairs.
The always-zero baseline had RMSE 0.624 on both test sets.

## Reproduce

From the recursive checkout, use a Python environment with its PySR
dependencies and Julia installed. The evaluation adds the requested
checkout to the Python import path in a fresh process for each arm.

```bash
git worktree add --detach ../PySR-master-eval a306393
export OPENBLAS_NUM_THREADS=1 PYTHON_JULIACALL_THREADS=1
python benchmarks/paired_vector_eval.py ordinary --checkout ../PySR-master-eval --output master-40.json
python benchmarks/paired_vector_eval.py ordinary --checkout ../PySR-master-eval --iterations 80 --output master-80.json
python benchmarks/paired_vector_eval.py recursive --checkout . --output recursive.json
python benchmarks/paired_vector_eval.py proposals --checkout . --seeds 0 --output proposals.json
```
