# Can symbolic search recover the native height gain and state correction?

Each example came from one randomized call to the [checkpoint 040 native
probe](../040/README.md). The evaluator chose one active, non-attitude state
index from 3–7 or 9–15. It exposed seven scalar inputs from the prior,
observation and covariance. Both magnetic and wind inhibition were off.
Two independent searches predicted the corresponding gain and the corrected
state. The gain was never an input to the state search. Feature selection
was source-assisted: the evaluator included covariance column 8. The
equations, input roles, constants and library were unknown to the search.

All methods used the same 384 training, 128 selection and 1,024 held-out
native calls. Searches began with four arithmetic primitives and no hints.
Each evolutionary search used 36 iterations over three fresh populations
(rounds), with four subpopulations per round. The matched staged control
disabled operator discovery. The additional rational regressor enumerated
monomials through degree two on the same seven columns and selected the
degree by validation. Its computational budget differs from evolutionary
search. One search seed supports an integration comparison only.

| Method | Gain max absolute error | State max absolute error | Calls within 1e-9, gain / state |
|---|---:|---:|---:|
| Staged PySR, primitives only | 0.0006101 | 60.2831 | 2 / 0 |
| Recursive PySR | 2.48665 | 60.7904 | 0 / 0 |
| Degree-bounded rational fit | 1.33e-15 | 7.60e-13 | 1024 / 1024 |

Search generated 83 gain candidates and 100 state candidates using learned
calls beyond supplied guesses. Neither winning equation retained a call.
The recursive gain winner omitted measurement variance entirely. The exact
exported winners, search evaluation counts and elapsed times are in
[results.json](results.json). The fits ran serially in one process, so the
first fit includes cold-start overhead.

Reading the [rational coefficients](rational-models.json) to rounding gives

    gain[i] = P[i,8] / (R + P[8,8])
    post[i] = (z*P[i,8] - P[i,8]*x[8] + x[i]*R + x[i]*P[8,8]) / (R + P[8,8])

Here the posterior equation was fitted directly to native state outputs.
Factoring it yields x[i] + gain[i]*(z - x[8]); that factorization is an
interpretation of the two numerical models. The frozen predictor evaluates
the unfactored coefficients. A later library search still needs to demonstrate
that it can use the fitted gain as a call. The domain covers selected
coordinates of the aided height correction. Definition coverage stays at 5/222.

From the repository root, with the pinned source and inventory available:

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 PYTHON_JULIACALL_THREADS=1
python benchmarks/ardupilot/height_fusion_search.py "$source_dir" "$inventory_dir" /tmp/height041
python benchmarks/ardupilot/height_fusion_search.py "$source_dir" "$inventory_dir" /tmp/height041 --replay
python benchmarks/ardupilot/height_fusion_rational.py "$source_dir" "$inventory_dir" /tmp/rational041
python benchmarks/ardupilot/height_fusion_rational.py "$source_dir" "$inventory_dir" /tmp/rational041 --replay
```
