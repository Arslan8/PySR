"""Compare archive seeding on a second switching family under matched budgets."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pysr.recursive import RecursivePySRRegressor
from pysr.recursive.callable import recover_callable


def make_step(indices):
    def step(*args):
        a, b, c = (args[i] for i in indices)
        return a - c if a * b > 0 else c * c + b

    return step


def evaluate(out, branch_trials=0):
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in (3, 4, 5):
        indices = np.random.default_rng(seed).permutation(3)
        step = make_step(indices)
        for pool in (0, 96):
            run = out / f"{seed}-{pool}"
            estimator = RecursivePySRRegressor(
                base_operators={2: ["+", "-", "*"], 3: ["where_positive"]},
                conditional_seed_pool=pool,
                conditional_branch_trials=branch_trials if pool else 0,
                rounds=3,
                total_search_budget=24,
                random_state=seed,
            )
            started = time.monotonic()
            recover_callable(
                step,
                [(-1, 1)] * 3,
                output=run,
                estimator=estimator,
                boundary_probes=True,
                seed=seed,
                training=160,
                selection=64,
            )
            elapsed = time.monotonic() - started
            frozen = estimator.load(run)
            x = np.random.default_rng(2000 + seed).uniform(-1, 1, (512, 3))
            for i, value in enumerate(
                (-0.0, 0.0, np.nextafter(0.0, -1.0), np.nextafter(0.0, 1.0))
            ):
                x[i * 16 : (i + 1) * 16, indices[0]] = value
            err = frozen.predict(x) - [step(*row) for row in x]
            results.append(
                {
                    "seed": seed,
                    "pool": pool,
                    "conditional_branch_trials": branch_trials if pool else 0,
                    "indices": indices.tolist(),
                    "equation": frozen.format_model(),
                    "fit_seconds": elapsed,
                    "iterations": sum(
                        e["iterations"] for e in frozen.discovery_history_
                    ),
                    "test_calls": len(x),
                    "mse": float(np.mean(err**2)),
                    "boundary_max_error": float(np.max(np.abs(err[:64]))),
                    "max_absolute_error": float(np.max(np.abs(err))),
                }
            )
            (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--branch-trials", type=int, default=0)
    args = p.parse_args()
    evaluate(args.output, args.branch_trials)
