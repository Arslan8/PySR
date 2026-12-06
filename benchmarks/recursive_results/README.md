# Recursive operator discovery experiments

The nested target produced a **depth-two definition in a later searched and selected model**. The experiment supplied only numerical rows and the primitives `+`, `-`, `*`. On seed 0 the selected hierarchy had test MSE 726.78. A single ordinary PySR search reached 717.25 on the same split. Seed 1 achieved zero held-out error with a depth-one library. Greater dependency depth did not consistently predict better fit.

## Trace a discovery

Open the [standalone example's frozen model and history](example/model.json.gz) with `RecursivePySRRegressor.load("benchmarks/recursive_results/example")` or `gzip -dc`. These are the first, third and fourth registered definitions, with short names for readability and rounded coefficients. The JSON stores their full-precision bodies and original content-derived IDs.

| Discovered after round (zero-based) | Body | Depth |
| --- | --- | ---: |
| 0 | `g(a) = ((a * a) * 33.52923743618158) + a` | 1 |
| 2 | `h(a) = g(a) - 17.185618228189536` | 2 |
| 3 | `k(a) = g(a) + a` | 2 |

In round 1 a front candidate applied `g` to the composite argument `((x0*x1) + x0) - (-1.010188878668746)`. In round 4 the returned front included the selected tree below. Its ID was absent from that round's seed list. Both calls to `h` share one definition charge.

```text
((h(x0) + ((x0*x1) * k(x1))) * x0) + (h(x0) + g(x1))
```

The selected tree has 17 compressed nodes, costs 42 description-length tokens including its three used definitions, and expands to 43 nodes. Four definitions appeared in winning models during fitting. This learned approximation contains fitted coefficients. The run demonstrates hierarchical search and leaves substantial error on the generating polynomial.

## Comparison design

Each target/seed used 200 training, 80 selection and 80 held-out rows. The ordinary arm ran one primitive-only PySR search. The restart arm ran five fresh primitive-only searches with seed migration. The one-level and recursive arms used five rounds with maximum definition depths of one and three respectively. All arms used the same observations, 60 total iterations, population settings, supported tree extraction and outer selection objective. Thus the ordinary arm measures an uninterrupted PySR search under the common model-selection rule. Timings include mining, registration, and fitting-time Julia compilation. Runs shared a process and compilation cache, and system load varied.

The repeated target was `a**4 + b**4`. The nested target was `((a*a + a)**2 + (b*b + b)**2)**2`. The control was `a - b*c`. The noisy repeated target added independent Gaussian noise with standard deviation 0.1 to all three splits. Each seed changed both data generation and search randomness. The experiment supports a mechanism demonstration and a small descriptive comparison.

## Reproduce

From this checkout with Python 3.10 or later:

```sh
python -m pip install -e .
PYTHON_JULIACALL_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/recursive_discovery.py
PYTHON_JULIACALL_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/recursive_discovery.py --output clean --seeds 0 1
PYTHON_JULIACALL_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/recursive_discovery.py --output noisy --targets repeated --seeds 0 --noise 0.1
python -m pytest -q pysr/test/test_recursive.py
```

The observed environment used Python 3.12.3, PySR 2.7.3, Julia 1.11.9, JuliaCall 0.9.36, SymbolicRegression.jl 2.7.2, DynamicExpressions.jl 2.13.0 and NumPy 2.5.5. Ten focused cases and two existing PySR tests passed. They include a three-argument Float32 function in a real PySR search, a fresh-process prediction check, and a bound check for a tree that would expand to more than two trillion nodes. The wheel built successfully and included all six recursive modules.

## Held-out results

DL is the model-plus-library token count. Expanded counts primitive nodes. Accepted counts distinct operators ever promoted. Used and depth refer to the frozen winner. Each row consumed 60 iterations.

| Target | Seed | Arm | Test MSE | Fit s | Evaluations | DL | Expanded | Accepted / used | Depth |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| repeated | 0 | ordinary | 0.14449 | 19.18 | 82749 | 19 | 15 | 0 / 0 | 0 |
| repeated | 0 | restart | 0.15455 | 3.40 | 80515 | 17 | 15 | 0 / 0 | 0 |
| repeated | 0 | one | 2.0104e-21 | 17.00 | 86292 | 21 | 39 | 2 / 1 | 1 |
| repeated | 0 | recursive | 0.31878 | 12.12 | 87890 | 19 | 13 | 1 / 0 | 0 |
| repeated | 1 | ordinary | 0.15634 | 0.37 | 84537 | 19 | 15 | 0 / 0 | 0 |
| repeated | 1 | restart | 0.1516 | 0.61 | 85497 | 23 | 17 | 0 / 0 | 0 |
| repeated | 1 | one | 1.1326e-31 | 12.81 | 78464 | 12 | 15 | 1 / 1 | 1 |
| repeated | 1 | recursive | 1.1326e-31 | 8.84 | 79406 | 12 | 15 | 1 / 1 | 1 |
| nested | 0 | ordinary | 717.25 | 0.37 | 90364 | 17 | 15 | 0 / 0 | 0 |
| nested | 0 | restart | 773.96 | 0.54 | 100007 | 25 | 21 | 0 / 0 | 0 |
| nested | 0 | one | 892.79 | 14.66 | 92309 | 47 | 47 | 3 / 3 | 1 |
| nested | 0 | recursive | 726.78 | 11.94 | 90832 | 42 | 43 | 4 / 3 | 2 |
| nested | 1 | ordinary | 1120.6 | 0.68 | 108921 | 33 | 23 | 0 / 0 | 0 |
| nested | 1 | restart | 1837.4 | 0.65 | 101802 | 29 | 23 | 0 / 0 | 0 |
| nested | 1 | one | 158.11 | 15.92 | 96905 | 29 | 63 | 3 / 2 | 1 |
| nested | 1 | recursive | 0 | 13.33 | 99245 | 17 | 47 | 2 / 1 | 1 |
| control | 0 | ordinary | 0 | 0.41 | 69661 | 5 | 5 | 0 / 0 | 0 |
| control | 0 | restart | 0 | 0.44 | 70217 | 5 | 5 | 0 / 0 | 0 |
| control | 0 | one | 0 | 18.13 | 68202 | 5 | 5 | 0 / 0 | 0 |
| control | 0 | recursive | 0 | 12.44 | 68202 | 5 | 5 | 0 / 0 | 0 |
| control | 1 | ordinary | 0 | 0.34 | 70830 | 5 | 5 | 0 / 0 | 0 |
| control | 1 | restart | 0 | 0.45 | 72028 | 5 | 5 | 0 / 0 | 0 |
| control | 1 | one | 0 | 15.76 | 74082 | 5 | 5 | 0 / 0 | 0 |
| control | 1 | recursive | 0 | 22.23 | 74288 | 5 | 5 | 0 / 0 | 0 |
| noisy repeated | 0 | ordinary | 0.012655 | 0.47 | 85981 | 25 | 21 | 0 / 0 | 0 |
| noisy repeated | 0 | restart | 0.012634 | 0.53 | 78795 | 15 | 15 | 0 / 0 | 0 |
| noisy repeated | 0 | one | 0.012634 | 14.09 | 81890 | 12 | 15 | 1 / 1 | 1 |
| noisy repeated | 0 | recursive | 0.012634 | 9.08 | 81890 | 12 | 15 | 1 / 1 | 1 |

Across the 28 reported fits the comparison consumed 1,680 iterations, 2,341,801 backend evaluations, and 226.8 summed fit-seconds. A separate standalone example consumed 60 iterations. Earlier smoke and instrumentation runs consumed 2,460 iterations across 41 fits. Those repeated runs are excluded from the comparison. Their outcomes, including the first run before evaluation counting was enabled, are in [development results](development-results.jsonl).

Both seeds recovered the control with five primitive nodes and an empty selected library. On the clean repeated target the recursive arm ranged from MSE 0.319 to approximately zero. The noisy repeated arms clustered around 0.0126. The results vary with target and seed, and give no basis for a general speedup claim.

[Full numerical results](results.jsonl) include the seeds, configurations, expressions, all three complexity measures and deepest operator in non-seed search results. Each archive contains per-run summaries and loadable frozen models with complete proposal, registration, seed and search histories. All 28 saved models were reloaded and checked against their recorded test MSE, evaluation budget and expanded predictions.

- [Clean repeated runs](repeated.zip)
- [Nested runs](nested.zip)
- [Control runs](control.zip)
- [Noisy repeated runs](noise.zip)
