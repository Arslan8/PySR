"""Probe resettable multichannel callables and test saved models on longer episodes."""

import argparse
import json
from pathlib import Path

import numpy as np

from pysr.recursive.callable import recover_callable
from pysr.recursive.history import load_history


def evaluate(out):
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        weights = rng.uniform(-1, 1, (2, 3))
        for decay in (0.0, 0.625):
            state = []

            def step(a, b, c):
                current = np.array([a, b, c])
                value = 0.375 + weights[0] @ current
                if state:
                    previous, output = state[-1]
                    value += weights[1] @ previous + decay * output
                state.append((current, value))
                return value

            run = out / f"{seed}-{decay}"
            recover_callable(
                step,
                [(-1, 1)] * 3,
                reset=state.clear,
                output=run,
                seed=seed,
                training=32,
                selection=12,
                episode_length=24,
                max_order=4,
            )
            model = load_history(run / "history.json")
            errors = []
            for _ in range(16):
                state.clear()
                x = rng.uniform(-1, 1, (128, 3))
                y = [step(*row) for row in x]
                errors.extend(model.predict(x) - y)
            results.append(
                dict(
                    seed=seed,
                    target_feedback=decay,
                    model=type(model).__name__,
                    test_steps=len(errors),
                    max_absolute_error=float(np.max(np.abs(errors))),
                    mse=float(np.mean(np.square(errors))),
                )
            )
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    evaluate(parser.parse_args().output)
