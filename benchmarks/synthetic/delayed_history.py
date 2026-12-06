"""Compare bounded history vocabularies on a callable with private delay memory."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pysr.recursive import RecursiveHistoryPySRRegressor
from pysr.recursive.callable import recover_callable
from pysr.recursive.expressions import Node, expand


def delayed_callable(delay, channel):
    memory = []

    def step(a, b):
        delayed = memory.pop(0) if len(memory) == delay else 0.0
        current = (a, b)
        memory.append(current[channel])
        return delayed * current[1 - channel]

    return step, memory.clear


def audit(out):
    """Check the frozen AST against the generator after all searches finish."""
    checks = []
    for row in json.loads((out / "results.json").read_text()):
        p, q, seed = row["input_lags"], row["feedback_lags"], row["seed"]
        run = out / f"seed-{seed}-lags-{p}-{q}"
        model = RecursiveHistoryPySRRegressor.load(run)
        tree = expand(
            model.equations_[0]["tree"],
            model.operator_library_,
            model.config["max_expanded_size"],
        )
        delay, channel = row["private_delay"], row["private_channel"]
        current = Node("variable", 1 - channel)
        delayed = Node("variable", 2 * delay + channel)
        layout_matches = model.config[
            "input_lags"
        ] >= delay and model.n_features_in_ - model.config["feedback_lags"] == 2 * (
            1 + model.config["input_lags"]
        )
        checks.append(
            {
                "run": run.name,
                "expanded_equation": model.export_model(expand_operators=True),
                "matches_reference_product": layout_matches
                and tree
                in (
                    Node("primitive", "*", (delayed, current)),
                    Node("primitive", "*", (current, delayed)),
                ),
            }
        )
    (out / "ast-audit.json").write_text(json.dumps(checks, indent=2) + "\n")


def evaluate(out):
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed)
        delay = int(rng.integers(1, 4))
        channel = int(rng.integers(2))
        step, reset = delayed_callable(delay, channel)
        for p, q in ((0, 1), (3, 3)):
            run = out / f"seed-{seed}-lags-{p}-{q}"
            estimator = RecursiveHistoryPySRRegressor(
                input_lags=p,
                feedback_lags=q,
                rounds=3,
                total_search_budget=24,
                random_state=seed,
                base_operators={2: ["+", "-", "*"]},
            )
            started = time.monotonic()
            recover_callable(
                step,
                [(-1, 1)] * 2,
                reset=reset,
                seed=seed,
                estimator=estimator,
                output=run,
                training=24,
                selection=12,
                episode_length=16,
            )
            elapsed = time.monotonic() - started
            frozen = RecursiveHistoryPySRRegressor.load(run)
            rng = np.random.default_rng(1000 + seed)
            errors = []
            for _ in range(12):
                x = rng.uniform(-1, 1, (96, 2))
                reset()
                errors.extend(frozen.predict(x) - [step(*row) for row in x])
            results.append(
                {
                    "seed": seed,
                    "private_delay": delay,
                    "private_channel": channel,
                    "input_lags": p,
                    "feedback_lags": q,
                    "fit_seconds": elapsed,
                    "test_steps": len(errors),
                    "iterations": sum(
                        event["iterations"] for event in frozen.discovery_history_
                    ),
                    "test_mse": float(np.mean(np.square(errors))),
                    "max_absolute_error": float(np.max(np.abs(errors))),
                    "equation": frozen.format_model(),
                }
            )
            (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    audit(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    evaluate(parser.parse_args().output)
