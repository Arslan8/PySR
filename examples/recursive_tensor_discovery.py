"""Discover a tensor operation and let PySR evolve both of its arguments."""

import argparse
import json
from pathlib import Path

import numpy as np

from pysr.recursive import RecursiveTensorPySRRegressor


def observations(shapes, seed):
    rng = np.random.default_rng(seed)
    for m, k, n in shapes:
        for _ in range(4):
            a = rng.uniform(0.3, 1.7, (m, k))
            b = rng.normal(size=(k, n))
            yield a.ravel(), b.ravel(), ((a * a) @ b).ravel()


def run(directory):
    model = RecursiveTensorPySRRegressor(
        base_operators={2: ["+", "*"]}, rounds=5, total_search_budget=50, maxsize=9
    )
    model.fit(
        observations([(2, 3, 5), (3, 2, 4)], 0),
        validation_data=observations([(4, 3, 2)], 1),
    )
    model.save(directory)
    restored = RecursiveTensorPySRRegressor.load(directory)
    print(restored.format_model())
    results = []
    for m, k, n in [(3, 4, 2), (5, 7, 3), (1, 6, 4)]:
        errors = []
        for a, b, y in observations([(m, k, n)], 2):
            pred = restored.predict(a.reshape(m, k), b.reshape(k, n)).ravel()
            np.testing.assert_array_equal(
                pred, restored.predict_flat(a, b, output_length=y.size)
            )
            errors.extend(pred - y)
        results.append(
            {
                "dimensions": [m, k, n],
                "pairs": 4,
                "max_error": float(np.max(np.abs(errors))),
                "mse": float(np.mean(np.square(errors))),
            }
        )
    best = restored.equations_[0]
    event = restored.discovery_history_[best["round"]]
    source = next(r for r in event["candidates"] if r["id"] == best["id"])
    report = {
        "model": restored.format_model(),
        "source": source,
        "source_round": best["round"],
        "compressed_nodes": best["compressed_size"],
        "description_length": best["description_length"],
        "test": results,
        "fit_seconds": restored.elapsed_seconds_,
        "rounds": [
            {k: r[k] for k in ("round", "iterations", "evaluations", "active")}
            for r in restored.discovery_history_
        ],
    }
    (directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    for row in results:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
