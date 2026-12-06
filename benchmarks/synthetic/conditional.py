"""Run matched primitive searches on synthetic continuous-input switching functions."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pysr.recursive import RecursivePySRRegressor
from pysr.recursive.callable import recover_callable


def make_target(test, high, low, composed):
    def target(*args):
        if composed:
            return args[high] * args[low] if args[test] > args[low] else args[low]
        return args[high] if args[test] > 0 else args[low]

    return target


def score(frozen, target, seed, test, low, composed):
    x = np.random.default_rng(1000 + seed).uniform(-1, 1, (512, 3))
    for i, val in enumerate(
        (0.0, -0.0, np.nextafter(0.0, 1.0), np.nextafter(0.0, -1.0))
    ):
        rows = x[i * 16 : (i + 1) * 16]
        if composed:
            threshold = rows[:, low]
            rows[:, test] = (
                threshold
                if i < 2
                else np.nextafter(threshold, np.copysign(np.inf, val))
            )
        else:
            rows[:, test] = val
    err = frozen.predict(x) - [target(*row) for row in x]
    return {
        "test_calls": len(x),
        "mse": float(np.mean(err**2)),
        "max_absolute_error": float(np.max(np.abs(err))),
        "boundary_max_error": float(np.max(np.abs(err[:64]))),
        "random_max_error": float(np.max(np.abs(err[64:]))),
        "equality_max_error": float(np.max(np.abs(err[:32]))),
        "adjacent_max_error": float(np.max(np.abs(err[32:64]))),
    }


def evaluate(
    out, composed=False, boundary_probes=False, conditional_seed_pool=0, mutate=True
):
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in (0, 1, 2):
        test, high, low = np.random.default_rng(seed).permutation(3)

        target = make_target(test, high, low, composed)
        for conditional in (False, True):
            grammar = {2: ["+", "-", "*"]}
            if conditional:
                grammar[3] = ["where_positive"]
            model = RecursivePySRRegressor(
                base_operators=grammar,
                rounds=3,
                conditional_seed_pool=conditional_seed_pool,
                conditional_seed_mutations=mutate,
                total_search_budget=24,
                random_state=seed,
            )
            run = out / f"{seed}-{conditional}"
            started = time.monotonic()
            recover_callable(
                target,
                [(-1, 1)] * 3,
                output=run,
                estimator=model,
                seed=seed,
                boundary_probes=boundary_probes,
                training=160,
                selection=64,
            )
            elapsed = time.monotonic() - started
            frozen = model.load(run)
            results.append(
                {
                    "seed": seed,
                    "conditional": conditional,
                    "composed": composed,
                    "boundary_probes": boundary_probes,
                    "conditional_seed_pool": conditional_seed_pool,
                    "conditional_seed_mutations": mutate,
                    "roles": [int(v) for v in (test, high, low)],
                    "equation": frozen.format_model(),
                    "expanded": frozen.export_model(expand_operators=True),
                    **score(frozen, target, seed, test, low, composed),
                    "iterations": sum(
                        e["iterations"] for e in frozen.discovery_history_
                    ),
                    "fit_seconds": elapsed,
                }
            )
            (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--composed", action="store_true")
    p.add_argument("--boundary-probes", action="store_true")
    p.add_argument("--conditional-seed-pool", type=int, default=0)
    p.add_argument("--archive-only", action="store_true")
    args = p.parse_args()
    evaluate(
        args.output,
        args.composed,
        args.boundary_probes,
        args.conditional_seed_pool,
        not args.archive_only,
    )
