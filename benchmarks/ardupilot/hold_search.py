"""Recover when the native selector takes its horizontal observation from stored position."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from cold_receiver import frozen
from position_selector import oracle

from pysr.recursive import RecursivePySRRegressor
from pysr.recursive.expressions import expand


def design(r, cutoff):
    mode, gps, height, mag, prior, dt, config = r
    return [mode, gps, height, mag, prior, dt < cutoff, config]


def observations(run, rows, seed, cutoff):
    rng = np.random.default_rng(seed)
    x = []
    y = []
    for row in rows:
        values = rng.normal(size=14)
        output = run(row, values)
        x.append(design(row, cutoff))
        y.append(np.array_equal(output[5:7], values[11:13]))
    return np.asarray(x, float), np.asarray(y, float)


def experiment(args):
    native, _ = oracle(args.source, args.inventory, args.out / "native")
    cutoff = frozen("061", "selector.json")["model"]["dt_boundary"]
    rows = list(
        itertools.product(
            range(2), range(2), range(2), range(2), range(2), (0.002, 0.01), range(3)
        )
    )
    rng = np.random.default_rng(6112)
    train = observations(
        native, [rows[i] for i in rng.integers(len(rows), size=768)], 6113, cutoff
    )
    selection = observations(
        native, [rows[i] for i in rng.integers(len(rows), size=256)], 6114, cutoff
    )
    test = observations(native, rows, 6115, cutoff)
    reports = []
    for recursive in (False, True):
        path = args.out / ("recursive" if recursive else "primitive")
        if not args.replay:
            est = RecursivePySRRegressor(
                base_operators={2: ["+", "-", "*"]},
                rounds=4,
                total_search_budget=100,
                max_learned_operators=6 if recursive else 0,
                maxsize=22,
                random_state=61,
                complexity_penalty=1e-10,
            )
            est.fit(*train, validation_data=selection)
            est.save(path)
        est = RecursivePySRRegressor.load(path)
        pred = est.predict(test[0])
        tree = est.equations_[0]["tree"]
        reports.append(
            {
                "recursive": recursive,
                "equation": est.format_model(),
                "tree": expand(
                    tree, est.operator_library_, est.config["max_expanded_size"]
                ).pack(),
                "selected_learned_calls": sum(t.kind == "learned" for t in tree.walk()),
                "wrong_decisions": int(((pred > 0.5) != test[1]).sum()),
                "max_score_error": float(abs(pred - test[1]).max()),
                "iterations": sum(r["iterations"] for r in est.discovery_history_),
                "evaluations": sum(r["evaluations"] for r in est.discovery_history_),
                "seconds": est.elapsed_seconds_,
            }
        )
        print(reports[-1]["equation"], reports[-1]["wrong_decisions"], flush=True)
    result = {
        "training": len(train[0]),
        "selection": len(selection[0]),
        "enumerated_settings": len(rows),
        "reports": reports,
    }
    path = args.out / "results.json"
    if args.replay:
        if result != json.loads(path.read_text()):
            raise ValueError("different replay")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "inventory", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--replay", action="store_true")
    experiment(p.parse_args())
