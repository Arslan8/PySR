"""Discover a scalar similarity rule from paired vectors. Run in an output directory."""

import json
from pathlib import Path

import numpy as np


def pairs(seed, count, lengths):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(count):
        n = lengths[i % len(lengths)]
        rho = rng.uniform(-1, 1)
        a, noise = rng.normal(size=(2, n))
        b = rho * a + np.sqrt(1 - rho * rho) * noise
        a = a * rng.uniform(0.6, 2) + rng.uniform(-2, 2)
        b = b * rng.uniform(0.6, 2) + rng.uniform(-2, 2)
        rows.append((a, b, np.array([np.corrcoef(a, b)[0, 1]])))
    return rows


def measure(model, rows):
    pred = np.array(
        [model.predict_flat(a, b, output_length=1).item() for a, b, y in rows]
    )
    y = np.array([r[2].item() for r in rows])
    return {
        "rmse": np.sqrt(np.mean((pred - y) ** 2)),
        "zero_rmse": np.sqrt(np.mean(y * y)),
        "max_error": np.max(np.abs(pred - y)),
        "example": [y[0], pred[0]],
    }


if __name__ == "__main__":
    from pysr.recursive import RecursiveVectorPySRRegressor

    result = {}
    for seed in [0, 1]:
        model = RecursiveVectorPySRRegressor(
            rounds=4, total_search_budget=40, maxsize=48, random_state=seed
        )
        model.fit(pairs(11, 96, [5, 8, 12]), validation_data=pairs(12, 48, [5, 8, 12]))
        model.save(f"model-{seed}")
        model = RecursiveVectorPySRRegressor.load(f"model-{seed}")
        raw = pairs(13, 128, [7, 16])
        transformed = [(3 * a + 9, 0.4 * b - 7, y) for a, b, y in raw]
        result[seed] = {
            "equation": model.format_model(),
            "raw": measure(model, raw),
            "shifted_scaled": measure(model, transformed),
            "seconds": model.elapsed_seconds_,
        }
        Path("result.json").write_text(json.dumps(result, indent=2))
        print(result[seed], flush=True)
