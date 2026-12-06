"""Exercise an installed package on anonymous synthetic numerical callables."""

import argparse
import json
from pathlib import Path

import numpy as np

from pysr.recursive import RecursivePySRRegressor
from pysr.recursive.callable import recover_callable
from pysr.recursive.guide import IndexedSearchGuide
from pysr.recursive.indexed import fit_indexed_callable


def indexed_trials(out):
    # Each callable is passed anonymously. Only the evaluator has its formula.
    combine = [np.multiply, np.subtract, np.add]
    reduce = [np.sum, np.min, np.max]
    trials = []
    for seed in (0, 1, 11):
        rng = np.random.default_rng(seed)
        f, g = combine[int(rng.integers(3))], reduce[int(rng.integers(3))]

        def truth(a, b, f=f, g=g):
            return g(f(a[:, :, None], b[None, :, :]), axis=1)

        def target(a, b):
            return truth(a.reshape(2, 3), b.reshape(3, 5)).ravel()

        held = [(rng.normal(size=(4, 2)), rng.normal(size=(2, 7))) for _ in range(64)]
        for label, guide in (
            ("absent", None),
            ("misleading", IndexedSearchGuide({("/", "product"): 1000})),
        ):
            stats = {}
            model = fit_indexed_callable(
                target,
                (6, 15),
                random_state=seed,
                guide=guide,
                exact_tolerance=0.0,
                statistics=stats,
            )
            errors = [float(np.max(np.abs(model(a, b) - truth(a, b)))) for a, b in held]
            trials.append(
                {
                    "seed": seed,
                    "hint": label,
                    "equation": model.equation(),
                    "train_calls": 12,
                    "selection_calls": 6,
                    "held_out_calls": len(held),
                    "max_absolute_error": max(errors),
                    "statistics": stats,
                }
            )
    (out / "indexed.json").write_text(json.dumps(trials, indent=2) + "\n")
    return trials


def main(out, budget):
    out.mkdir(parents=True, exist_ok=False)
    indexed = indexed_trials(out)

    def target(a, b):
        return (a * a + a) ** 2 + (b * b + b) ** 2

    scalar_dir = out / "scalar"
    model = recover_callable(
        target,
        [(-1.5, 1.5)] * 2,
        output=scalar_dir,
        training=160,
        selection=64,
        estimator=RecursivePySRRegressor(
            base_operators={2: ["+", "-", "*"]},
            rounds=3,
            total_search_budget=budget,
            random_state=0,
        ),
    )
    frozen = RecursivePySRRegressor.load(scalar_dir)
    xs = np.random.default_rng(1709).uniform(-1.5, 1.5, (256, 2))
    errors = frozen.predict(xs) - np.array([target(*x) for x in xs])
    report = {
        "scalar": {
            "equation": frozen.format_model(),
            "expanded_equation": frozen.export_model(expand_operators=True),
            "held_out_calls": 256,
            "max_absolute_error": float(np.max(np.abs(errors))),
            "test_mse": float(np.mean(errors**2)),
            "budget_iterations": budget,
            "fit_iterations": sum(e["iterations"] for e in model.discovery_history_),
            "source_digest": json.loads((scalar_dir / "manifest.json").read_text())[
                "source_sha256"
            ],
            "library_size": len(model.operator_library_),
        },
        "indexed": indexed,
    }
    (out / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--budget", type=int, default=36)
    args = p.parse_args()
    main(args.out, args.budget)
