"""Compare search orderings with identical verification on independent observations."""

from time import perf_counter

import numpy as np

from pysr.recursive.guide import IndexedSearchGuide
from pysr.recursive.indexed import fit_indexed_operator


def guide_corpus():
    # Train on vector inner products and other vector reductions. No matrix layouts.
    rng = np.random.default_rng(93)
    for primitive, op in [("*", np.multiply), ("+", np.add)]:
        for reducer, reduce in [("sum", np.sum), ("max", np.max), ("min", np.min)]:
            rows = []
            for _ in range(240):
                a, b = rng.normal(size=(2, rng.integers(2, 10)))
                rows.append((a, b, np.atleast_1d(reduce(op(a, b)))))
            yield (primitive, reducer), rows


def sample(shape, rng, kind):
    m, k, n = shape
    for _ in range(4):
        a, b = rng.normal(size=(m, k)), rng.normal(size=(k, n))
        y = a @ b if kind == "matmul" else (a[:, :, None] - b).max(axis=1)
        yield a.ravel(), b.ravel(), y.ravel()


def main():
    started = perf_counter()
    prior = {("*", "sum"): 2.0}
    ml = IndexedSearchGuide().fit(guide_corpus())
    combined = IndexedSearchGuide(prior)
    combined.classifier, combined.families = ml.classifier, ml.families
    print("offline seconds", round(perf_counter() - started, 3))
    for kind in ("matmul", "max-difference"):
        for seed in range(3):
            rng = np.random.default_rng(seed)
            train, val, test = [
                list(sample(shape, rng, kind))
                for shape in [(2, 3, 5), (4, 3, 2), (5, 7, 3)]
            ]
            for name, guide in [
                ("ordinary", None),
                ("ML", ml),
                ("prior", IndexedSearchGuide(prior)),
                ("both", combined),
            ]:
                stats = {}
                started = perf_counter()
                op = fit_indexed_operator(
                    train,
                    validation_data=val,
                    statistics=stats,
                    guide=guide,
                    exact_tolerance=1e-24,
                )
                elapsed = perf_counter() - started
                error = max(
                    np.max(np.abs(op.predict_flat(a, b, output_length=y.size) - y))
                    for a, b, y in test
                )
                print(
                    kind,
                    seed,
                    name,
                    stats["training_candidates"],
                    round(elapsed * 1000, 2),
                    error,
                )


if __name__ == "__main__":
    main()
