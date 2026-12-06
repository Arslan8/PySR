"""Search a yaw equation using the quaternion returned by native magnetic alignment."""

import argparse
import json
from pathlib import Path

import mag_heading as mag
import numpy as np

from pysr.recursive import RecursivePySRRegressor
from pysr.recursive.expressions import expand


def dataset(run, seed, n):
    rng = np.random.default_rng(seed)
    x, y = [], []
    for i in range(n):
        r, q, p, d = mag.sample(rng, i)
        d[9] = 1
        a = mag.angles(q[0])
        obs = run(r, q, p, d)[0][0]
        level = mag.quat(*a[:2], 0) * [1, -1, -1, -1]
        yaw = mag.multiply(obs, level)
        x.append(mag.field_inputs(r, q[0]))
        y.append(2 * np.arctan2(yaw[3], yaw[0]))
    return np.array(x), np.array(y)


def experiment(args):
    run, hashes = mag.oracle(args.source, args.inventory, args.out / "native")
    train = dataset(run, 5810, 384)
    val = dataset(run, 5811, 128)
    result = []
    for disc in (False, True):
        path = args.out / ("recursive" if disc else "primitive")
        if not args.replay:
            est = RecursivePySRRegressor(
                base_operators={2: ["+", "-", "*", "atan2"]},
                rounds=4,
                total_search_budget=80,
                random_state=58,
                max_learned_operators=5 if disc else 0,
                maxsize=19,
                complexity_penalty=1e-10,
            )
            est.fit(*train, validation_data=val)
            est.save(path)
        est = RecursivePySRRegressor.load(path)
        x, y = dataset(run, 5812, 1024)
        err = np.abs(est.predict(x) - y)
        tree = est.equations_[0]["tree"]
        result.append(
            {
                "discovery": disc,
                "equation": est.format_model(),
                "tree": expand(
                    tree, est.operator_library_, est.config["max_expanded_size"]
                ).pack(),
                "calls": sum(t.kind == "learned" for t in tree.walk()),
                "max_error": float(err.max()),
                "failures": int((err > 1e-9).sum()),
                "iterations": sum(t["iterations"] for t in est.discovery_history_),
                "evaluations": sum(t["evaluations"] for t in est.discovery_history_),
                "seconds": est.elapsed_seconds_,
            }
        )
        print(result[-1]["equation"], result[-1]["failures"], flush=True)
    dest = args.out / "results.json"
    report = {"hashes": hashes, "held_out": 1024, "reports": result}
    if args.replay:
        if report != json.loads(dest.read_text()):
            raise ValueError("replay differs")
    else:
        dest.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("source", "inventory", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--replay", action="store_true")
    experiment(p.parse_args())
