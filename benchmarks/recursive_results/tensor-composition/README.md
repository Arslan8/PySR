# Registered tensor operator in a later PySR search

The generator computes `(A * A) @ B` using elementwise multiplication for the first operation. It samples the entries of A uniformly on [0.3, 1.7] and B from a standard normal distribution. The learner receives two flat input buffers and one flat target. The training set contains eight examples across two size triples, with four selection examples of a third size.

The initial enumeration scored 192 indexed programs on training rows and 16 on selection rows. Its best direct call had normalized selection MSE 0.142. The staged driver compiled that program as a binary Julia operator. In round zero, the front contained the following model, which was absent from the supplied guesses:

```text
f1(a0, a1)[i,j] = sum_k(a0[i,k] * a1[k,j])
y = f1(x0 * x0, x1)
```

Five fresh serial searches consumed 50 total PySR iterations and 17,670 backend evaluations. The complete fit took 35.5 seconds in this run. Later rounds registered additional proposals including one depth-two definition. The final winner used one definition, had five compressed expression nodes, and cost 18 description-length tokens. This is one fixed-seed integration experiment.

| Held-out dimensions (m, k, n) | Pairs | Maximum absolute error |
| --- | ---: | ---: |
| (3, 4, 2) | 4 | 4.44e-16 |
| (5, 7, 3) | 4 | 8.88e-16 |
| (1, 6, 4) | 4 | 1.78e-15 |

Run `python examples/recursive_tensor_discovery.py --output tensor-run` from the repository root. Use `RecursiveTensorPySRRegressor.load("benchmarks/recursive_results/tensor-composition")` to inspect the published model without repeating a fit. [Results](result.json) · [Frozen definitions, models, seeds, and search history](model.json.gz)
