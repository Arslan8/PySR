"""Fit least-squares R², then transfer its learned operation to Spearman correlation."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from pysr.recursive import RecursiveVectorPySRRegressor


def rows(seed, count, lengths):
    rng = np.random.default_rng(seed)
    for i in range(count):
        a, noise = rng.normal(size=(2, lengths[i % len(lengths)]))
        slope = rng.uniform(-2, 2)
        b = slope * a + rng.uniform(0.1, 2) * noise + rng.uniform(-5, 5)
        a = rng.uniform(0.3, 2) * a + rng.uniform(-4, 4)
        design = np.column_stack([np.ones(len(a)), a])
        pred = design @ np.linalg.lstsq(design, b, rcond=None)[0]
        yield (
            a,
            b,
            np.array([1 - np.sum((b - pred) ** 2) / np.sum((b - b.mean()) ** 2)]),
        )


def rank_rows(seed, count, lengths):
    for a, b, _ in rows(seed, count, lengths):
        a, b = np.round(a, 1), np.round(b, 1)
        if np.ptp(a) and np.ptp(b):
            yield a, b, np.array([spearmanr(a, b).statistic])


def record(model, directory, test):
    model.save(directory)
    frozen = RecursiveVectorPySRRegressor.load(directory)
    best = frozen.equations_[0]
    calls = [n.value for n in best["tree"].walk() if n.kind == "learned"]
    errors = [frozen.predict(a, b).item() - y.item() for a, b, y in test]
    evidence = {
        "expression": frozen.format_model(),
        "tree": best["tree"].pack(),
        "call_sites": calls,
        "origin": best["origin"],
        "round": best["round"],
        "test_pairs": len(errors),
        "test_rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "supplied_guess": best["id"]
        in frozen.discovery_history_[best["round"]]["guesses"],
    }
    print(evidence["expression"], flush=True)
    print("Test RMSE", evidence["test_rmse"], flush=True)
    (directory / "result.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return frozen, calls


def run(output):
    model = RecursiveVectorPySRRegressor(
        discover_components=True,
        rounds=3,
        total_search_budget=30,
        beam_width=12,
        random_state=0,
    )
    model.fit(rows(11, 96, [5, 8, 12]), validation_data=rows(12, 48, [5, 8, 12]))
    frozen, calls = record(model, output / "r2", rows(13, 128, [7, 16]))
    if len(set(calls)) != 1:
        raise RuntimeError("The R² run did not select a unique reusable operator")
    learned = frozen.operator_library_[calls[0]]
    rank_model = RecursiveVectorPySRRegressor(
        base_operators={1: ["sum", "mean", "sqrt", "rank"], 2: ["+", "-", "*", "/"]},
        rounds=2,
        total_search_budget=12,
        random_state=1,
    )
    rank_model.fit(
        rank_rows(21, 96, [5, 8, 12]),
        validation_data=rank_rows(22, 48, [5, 8, 12]),
        reuse_operator=learned,
    )
    record(rank_model, output / "spearman", rank_rows(23, 128, [7, 16]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
