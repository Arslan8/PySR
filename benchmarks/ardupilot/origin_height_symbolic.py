"""Find a reference-height equation from newly acquired native origins."""

import argparse
import json
from pathlib import Path

import gps_alignment
import gps_arrivals
import numpy as np
from run import SOURCE_REV

from pysr.recursive import RecursivePySRRegressor
from pysr.recursive.expressions import expand


def dataset(native, rng, n, scale):
    x = []
    y = []
    for _ in range(n):
        row = np.zeros(39)
        row[:3] = 15000
        row[[3, 8, 9, 10, 12, 14, 16, 17, 20, 28, 29, 30, 31]] = [
            3,
            1,
            8,
            1,
            1,
            1,
            0.5,
            0.5,
            1,
            100,
            255,
            100,
            6,
        ]
        row[[5, 38]] = rng.integers(-15000, 15000, 2)
        row[23:25] = rng.integers(-500000000, 500000000, 2)
        row[35:37] = rng.uniform(-20, 20, 2)
        row[37] = rng.integers(2)
        o = native(row[None, :], 0)[0]
        if not o[25]:
            raise ValueError("origin not acquired")
        x.append([row[5] * scale, row[38] * scale, row[35], row[36], row[37]])
        y.append(o[29])
    return np.array(x), np.array(y)


def experiment(args):
    native, _, digest = gps_alignment.oracle(
        args.source, args.inventory, args.out / "native", cold=True
    )
    scale = json.loads((gps_arrivals.HERE / "checkpoints/054/model.json").read_text())[
        "metres_per_cm"
    ]
    train, val = [
        dataset(native, np.random.default_rng(seed), n, scale)
        for seed, n in ((5410, 384), (5411, 128))
    ]
    reports = []
    for discovery in (False, True):
        path = args.out / ("recursive" if discovery else "primitive")
        if not args.replay:
            est = RecursivePySRRegressor(
                base_operators={2: ["+", "-", "*"], 3: ["where_positive"]},
                rounds=3,
                total_search_budget=36,
                max_learned_operators=4 if discovery else 0,
                conditional_seed_pool=128,
                conditional_branch_trials=256,
                conditional_predicate_trials=256,
                complexity_penalty=1e-9,
                maxsize=23,
                random_state=54,
            )
            est.fit(*train, validation_data=val)
            est.save(path)
        est = RecursivePySRRegressor.load(path)
        x, y = dataset(native, np.random.default_rng(5412), 1024, scale)
        err = np.abs(est.predict(x) - y)
        tree = est.equations_[0]["tree"]
        reports.append(
            {
                "discovery": discovery,
                "equation": est.format_model(),
                "tree": expand(
                    tree, est.operator_library_, est.config["max_expanded_size"]
                ).pack(),
                "selected_calls": sum(t.kind == "learned" for t in tree.walk()),
                "iterations": sum(h["iterations"] for h in est.discovery_history_),
                "evaluations": sum(h["evaluations"] for h in est.discovery_history_),
                "seconds": est.elapsed_seconds_,
                "max_abs_error": float(err.max()),
                "passed": int((err <= 1e-9).sum()),
            }
        )
        print(reports[-1]["equation"], reports[-1]["passed"], flush=True)
    result = {
        "revision": SOURCE_REV,
        "gps_sha256": digest,
        "inputs": [
            "fix_alt_m",
            "external_alt_m",
            "state_down_m",
            "output_down_m",
            "external_valid",
        ],
        "held_out": 1024,
        "reports": reports,
    }
    path = args.out / "results.json"
    if args.replay:
        if result != json.loads(path.read_text()):
            raise ValueError("replay differs")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "inventory", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--replay", action="store_true")
    experiment(p.parse_args())
