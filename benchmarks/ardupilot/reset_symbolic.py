"""Search the native position-reset equation for fresh, co-located GPS fixes."""

import argparse
import json
from pathlib import Path

import aiding_reset
import numpy as np

from pysr.recursive import RecursivePySRRegressor
from pysr.recursive.expressions import expand


def samples(run, model, seed, n):
    rng = np.random.default_rng(seed)
    x, y = [], []
    for i in range(n):
        r, g, s, p, d = aiding_reset.sample(rng, i)
        r[0] = r[2] = 20000
        r[1] = 0
        r[6:8] = rng.integers(19000, 21000, size=2)
        g[8:14] = 0
        state, _, _ = run(r, g, s, p, d)
        delta = (r[6] - r[7]) * model["time_gain"]
        x.append([r[28], float(np.float32(g[4])), delta])
        y.append(state[0, 3])
    return np.array(x), np.array(y)


def main(args):
    native, _, _ = aiding_reset.oracle(args.source, args.inventory, args.out / "native")
    m = json.loads((args.checkpoint / "model.json").read_text())
    train = samples(native, m, 5611, 256)
    val = samples(native, m, 5612, 128)
    result = []
    for discovery in (False, True):
        path = args.out / ("recursive" if discovery else "primitive")
        if not args.replay:
            est = RecursivePySRRegressor(
                base_operators={2: ["+", "-", "*"]},
                rounds=3,
                total_search_budget=30,
                max_learned_operators=4 if discovery else 0,
                maxsize=15,
                random_state=56,
                complexity_penalty=1e-10,
            )
            est.fit(*train, validation_data=val)
            est.save(path)
        est = RecursivePySRRegressor.load(path)
        x, y = samples(native, m, 5613, 1024)
        err = np.abs(est.predict(x) - y)
        t = est.equations_[0]["tree"]
        result.append(
            {
                "discovery": discovery,
                "equation": est.format_model(),
                "tree": expand(
                    t, est.operator_library_, est.config["max_expanded_size"]
                ).pack(),
                "selected_calls": sum(n.kind == "learned" for n in t.walk()),
                "max_error": float(err.max()),
                "failures": int((err > 1e-9).sum()),
                "evaluations": sum(h["evaluations"] for h in est.discovery_history_),
                "iterations": sum(h["iterations"] for h in est.discovery_history_),
                "seconds": est.elapsed_seconds_,
            }
        )
        print(result[-1]["equation"], flush=True)
    p = args.out / "results.json"
    if args.replay:
        if json.loads(p.read_text()) != result:
            raise ValueError("replay differs")
    else:
        p.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "checkpoint", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    main(p.parse_args())
