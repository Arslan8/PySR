"""Compare affine and symbolic recurrence recovery on identical synthetic episodes."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pysr.recursive import RecursiveHistoryPySRRegressor
from pysr.recursive.callable import recover_callable
from pysr.recursive.history import load_history


def evaluate(out):
    out.mkdir(parents=True, exist_ok=False)
    results = []
    state = [0.0]

    def reset():
        state[0] = 0.0

    def step(a, b):
        state[0] = a * a + b * state[0]
        return state[0]

    for seed in (0, 1, 2):
        for family in ("affine", "symbolic"):
            estimator = (
                None
                if family == "affine"
                else RecursiveHistoryPySRRegressor(
                    base_operators={2: ["+", "-", "*"]},
                    rounds=3,
                    total_search_budget=24,
                    random_state=seed,
                )
            )
            run = out / f"{family}-{seed}"
            started = time.monotonic()
            recover_callable(
                step,
                [(-1, 1), (-0.8, 0.8)],
                reset=reset,
                output=run,
                estimator=estimator,
                seed=seed,
                training=24,
                selection=12,
                episode_length=16,
                max_order=3,
            )
            fit_seconds = time.monotonic() - started
            model = (
                load_history(run / "history.json")
                if estimator is None
                else RecursiveHistoryPySRRegressor.load(run)
            )
            rng = np.random.default_rng(1000 + seed)
            residuals = []
            for _ in range(12):
                x = rng.uniform([-1, -0.8], [1, 0.8], size=(96, 2))
                reset()
                residuals.extend(model.predict(x) - [step(*row) for row in x])
            results.append(
                {
                    "seed": seed,
                    "family": family,
                    "fit_seconds": fit_seconds,
                    "iterations": sum(r["iterations"] for r in model.discovery_history_)
                    if estimator
                    else None,
                    "test_steps": len(residuals),
                    "mse": float(np.mean(np.square(residuals))),
                    "max_absolute_error": float(np.max(np.abs(residuals))),
                    "equation": model.format_model() if estimator else None,
                }
            )
            (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    evaluate(parser.parse_args().output)
