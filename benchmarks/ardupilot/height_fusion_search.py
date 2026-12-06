"""Blind arithmetic search on scalar projections of native barometer calls."""

import argparse
import json
from pathlib import Path

import numpy as np
from height_fusion_input import native_probe, sample
from run import SOURCE_REV

from pysr.recursive import RecursivePySRRegressor

COLUMNS = ["z", "P[i,8]", "x[i]", "R", "x[8]", "P[i,i]", "P[8,8]"]
ATOL = 1e-9


def dataset(observe, seed, n):
    rng = np.random.default_rng(seed)
    features, targets = [], []
    for _ in range(n):
        x, p, z, r, _ = sample(rng, "nominal")
        i = int(rng.choice([3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15]))
        post, _, gain, healthy = observe(x, p, z, r, 0)
        if not healthy:
            raise ValueError("unexpected rejection of positive-semidefinite prior")
        features.append([z, p[i, 8], x[i], r, x[8], p[i, i], p[8, 8]])
        targets.append([gain[i], post[i]])
    return np.asarray(features), np.asarray(targets)


def run(source, inventory, out, replay):
    observe, digest = native_probe(source, inventory, out / "probe")
    train, selection, test = [
        dataset(observe, seed, size)
        for seed, size in [(4100, 384), (4101, 128), (4102, 1024)]
    ]
    results = []
    for index, target in enumerate(["gain", "posterior_state"]):
        for enabled in [False, True]:
            path = out / f"{target}-{enabled}"
            if not replay:
                estimator = RecursivePySRRegressor(
                    base_operators={2: ["+", "-", "*", "/"]},
                    rounds=3,
                    total_search_budget=36,
                    max_learned_operators=4 if enabled else 0,
                    complexity_penalty=1e-7,
                    random_state=41,
                    maxsize=23,
                )
                estimator.fit(
                    train[0],
                    train[1][:, index],
                    validation_data=(selection[0], selection[1][:, index]),
                )
                estimator.save(path)
            estimator = RecursivePySRRegressor.load(path)
            error = estimator.predict(test[0]) - test[1][:, index]
            history = estimator.discovery_history_
            row = {
                "target": target,
                "discovery": enabled,
                "equation": estimator.format_model(),
                "expanded": estimator.export_model(expand_operators=True),
                "selected_learned_calls": sum(
                    n.kind == "learned" for n in estimator.equations_[0]["tree"].walk()
                ),
                "unsupplied_candidates_with_calls": sum(
                    bool(c["used"]) and not c["supplied_guess"]
                    for e in history
                    for c in e["candidates"]
                ),
                "iterations": sum(e["iterations"] for e in history),
                "evaluations": sum(e["evaluations"] for e in history),
                "seconds": estimator.elapsed_seconds_,
                "max_abs_error": float(np.max(np.abs(error))),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "passed_calls": int(np.count_nonzero(np.abs(error) <= ATOL)),
            }
            results.append(row)
            print(row, flush=True)
    result = {
        "revision": SOURCE_REV,
        "wrapper_sha256": digest,
        "columns": COLUMNS,
        "absolute_tolerance": ATOL,
        "test_calls": len(test[0]),
        "results": results,
    }
    path = out / "results.json"
    if replay:
        if json.loads(path.read_text()) != result:
            raise RuntimeError("frozen-model audit differs")
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["source", "inventory", "out"]:
        p.add_argument(arg, type=Path)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    run(args.source, args.inventory, args.out, args.replay)
