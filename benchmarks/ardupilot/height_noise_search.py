"""Primitive-only and recursive symbolic search for native height observation variance."""

import argparse
import json
from pathlib import Path

import numpy as np
from height_selection import oracle
from run import SOURCE_REV

from pysr.recursive import RecursivePySRRegressor
from pysr.recursive.expressions import expand


def dataset(run, seed, n):
    rng = np.random.default_rng(seed)
    x = np.column_stack(
        (rng.uniform(0.15, 9.95, n).astype(np.float32), rng.integers(0, 2, (n, 2)))
    )
    # Force fresh, immediately available pressure measurements on a regular clock.
    rows = np.zeros((n, 21))
    t = np.arange(1, n + 1) * 200
    rows[:, 0] = rows[:, 1] = rows[:, 2] = rows[:, 20] = t
    rows[:, 12] = x[:, 0]
    rows[:, 14:16] = x[:, 1:]
    observed = run(rows, 0, 0)
    if not (observed[:, 6] == 1).all():
        raise ValueError("missing native height observation")
    return x, observed[:, 9]


def experiment(source, inventory, out, replay, conditional=False):
    native, digest = oracle(source, inventory, out / "native")
    train, val = [dataset(native, seed, n) for seed, n in [(5110, 384), (5111, 128)]]
    rows = []
    for enabled in (False, True):
        path = out / ("recursive" if enabled else "primitive")
        if not replay:
            est = RecursivePySRRegressor(
                base_operators={
                    2: ["+", "-", "*", "/"],
                    **({3: ["where_positive"]} if conditional else {}),
                },
                conditional_seed_pool=128 if conditional else 0,
                conditional_branch_trials=512 if conditional else 0,
                rounds=3,
                total_search_budget=36,
                maxsize=23,
                max_learned_operators=4 if enabled else 0,
                complexity_penalty=1e-9,
                random_state=51,
            )
            est.fit(*train, validation_data=val)
            est.save(path)
        est = RecursivePySRRegressor.load(path)
        x, y = dataset(native, 5113 if conditional else 5112, 1024)
        if enabled and conditional:
            tree = expand(
                est.equations_[0]["tree"],
                est.operator_library_,
                est.config["max_expanded_size"],
            )
            exported = out / "variance-tree.json"
            if replay:
                if tree.pack() != json.loads(exported.read_text()):
                    raise ValueError("selected expression differs")
            else:
                exported.write_text(json.dumps(tree.pack(), indent=2) + "\n")
        errors = est.predict(x) - y
        row = {
            "discovery": enabled,
            "equation": est.format_model(),
            "expanded": est.export_model(expand_operators=True),
            "selected_calls": sum(
                n.kind == "learned" for n in est.equations_[0]["tree"].walk()
            ),
            "unsupplied_candidates_using_calls": sum(
                bool(c["used"]) and not c["supplied_guess"]
                for h in est.discovery_history_
                for c in h["candidates"]
            ),
            "max_abs_error": float(np.abs(errors).max()),
            "rmse": float(np.sqrt(np.mean(errors**2))),
            "passed_at_1e-9": int((np.abs(errors) <= 1e-9).sum()),
            "seconds": est.elapsed_seconds_,
            "iterations": sum(h["iterations"] for h in est.discovery_history_),
            "evaluations": sum(h["evaluations"] for h in est.discovery_history_),
        }
        print(row, flush=True)
        rows.append(row)
    result = {
        "revision": SOURCE_REV,
        "member_sha256": digest,
        "inputs": ["noise", "takeoff", "touchdown"],
        "held_out": 1024,
        "results": rows,
    }
    path = out / "results.json"
    if replay:
        if result != json.loads(path.read_text()):
            raise ValueError("frozen search replay differs")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--conditional", action="store_true")
    args = p.parse_args()
    experiment(args.source, args.inventory, args.out, args.replay, args.conditional)
