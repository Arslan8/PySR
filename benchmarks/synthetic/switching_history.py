"""Recover a switching recurrence and replay it across long independent episodes."""

import argparse
import json
import time
from collections import deque
from itertools import product
from pathlib import Path

import numpy as np

from pysr.recursive import RecursiveHistoryPySRRegressor
from pysr.recursive.callable import recover_callable


def make_target():
    last = 0.0

    def reset():
        nonlocal last
        last = 0.0

    def step(a, b):
        nonlocal last
        last = b * (a + b) if last > a else b - a
        return last

    return step, reset


def score(frozen, seed):
    rng = np.random.default_rng(9000 + seed)
    step, reset = make_target()
    errors = []
    for episode in range(12):
        x = (
            rng.uniform(-1, 1, (96, 2))
            if episode < 6
            else rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0], (96, 2))
        )
        reset()
        errors.append(frozen.predict(x) - [step(*row) for row in x])
    errors = np.asarray(errors)
    return {
        "test_steps": errors.size,
        "random_max_error": float(np.max(np.abs(errors[:6]))),
        "grid_max_error": float(np.max(np.abs(errors[6:]))),
        "mse": float(np.mean(errors**2)),
    }


def check_finite_domain(frozen):
    """Check all reachable paired states for this known one-output-feedback oracle."""
    if (
        frozen.config["input_lags"],
        frozen.config["feedback_lags"],
        frozen.n_features_in_,
    ) != (0, 1, 3):
        raise ValueError("this audit expects two inputs and one feedback coordinate")
    alphabet = list(product((-1.0, -0.5, 0.0, 0.5, 1.0), repeat=2))
    step, reset = make_target()
    initial = np.float64(0.0).tobytes()
    seen = {(initial, initial)}
    queue = deque([()])
    edges = 0
    while queue:
        prefix = queue.popleft()
        for pair in alphabet:
            sequence = (*prefix, pair)
            reset()
            for a, b in sequence:
                expected = step(a, b)
            predicted = float(frozen.predict(sequence)[-1])
            edges += 1
            if expected != predicted:
                return {
                    "status": "counterexample",
                    "inputs": sequence,
                    "reference": expected,
                    "prediction": predicted,
                    "transitions_checked": edges,
                }
            state = (np.float64(expected).tobytes(), np.float64(predicted).tobytes())
            if state not in seen:
                seen.add(state)
                queue.append(sequence)
    return {
        "status": "equivalent",
        "reachable_pairs": len(seen),
        "input_pairs": len(alphabet),
        "transitions_checked": edges,
    }


def evaluate(out):
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in (6, 7, 8):
        for trials in (0, 768):
            estimator = RecursiveHistoryPySRRegressor(
                base_operators={2: ["+", "-", "*"], 3: ["where_positive"]},
                conditional_seed_pool=96,
                conditional_branch_trials=trials,
                rounds=3,
                total_search_budget=24,
                random_state=seed,
            )
            step, reset = make_target()
            run = out / f"{seed}-{trials}"
            start = time.monotonic()
            recover_callable(
                step,
                [(-1, 1)] * 2,
                reset=reset,
                output=run,
                estimator=estimator,
                training=24,
                selection=12,
                episode_length=16,
                seed=seed,
                boundary_probes=True,
            )
            elapsed = time.monotonic() - start
            frozen = RecursiveHistoryPySRRegressor.load(run)
            results.append(
                {
                    "seed": seed,
                    "branch_trials": trials,
                    "equation": frozen.format_model(),
                    "fit_seconds": elapsed,
                    "iterations": sum(
                        e["iterations"] for e in frozen.discovery_history_
                    ),
                    **score(frozen, seed),
                }
            )
            (out / "results.json").write_text(
                json.dumps(results, indent=2, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    if not args.audit_only:
        evaluate(args.output)
    checked = {
        path.parent.name: check_finite_domain(
            RecursiveHistoryPySRRegressor.load(path.parent)
        )
        for path in sorted(args.output.glob("*/model.json"))
    }
    if not checked:
        raise ValueError("no saved models to audit")
    (args.output / "finite-domain.json").write_text(
        json.dumps(checked, indent=2, allow_nan=False) + "\n"
    )
