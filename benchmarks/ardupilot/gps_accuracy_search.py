"""Search on one receiver channel and evaluate the frozen expression on the other two."""

import argparse
import json
from pathlib import Path

import numpy as np
from gps_arrivals import HERE, F, oracle, probe
from run import SOURCE_REV

from pysr.recursive import RecursivePySRRegressor
from pysr.recursive.expressions import expand


def samples(run, model, seed, n, channel):
    rng = np.random.default_rng(seed)
    x, y = [], []
    for _ in range(n):
        dt = int(rng.integers(72, 4900))
        r = probe([12000, 12000 + dt])
        field = 10 + channel * 2
        r[:, field] = 1
        r[:, field + 1] = rng.uniform(0, 35, 2)
        observed = run(r, 0)
        retention = 1 - float(F(model["rate_per_ms"]) * F(dt))
        x.append([observed[0, 4 + channel], float(F(r[1, field + 1])), retention])
        y.append(observed[1, 4 + channel])
    return np.array(x), np.array(y)


def experiment(args):
    run, _, digest = oracle(args.source, args.inventory, args.out / "native")
    family = json.loads((HERE / "checkpoints/052/model.json").read_text())["accuracy"]
    train, selection = [
        samples(run, family, seed, n, 0) for seed, n in ((5220, 512), (5221, 160))
    ]
    reports = []
    for discovery in (False, True):
        path = args.out / ("recursive" if discovery else "primitive")
        if not args.replay:
            est = RecursivePySRRegressor(
                base_operators={2: ["+", "-", "*"], 3: ["where_positive"]},
                conditional_seed_pool=128,
                conditional_branch_trials=512,
                conditional_predicate_trials=512 if args.composed_tests else 0,
                rounds=3,
                max_learned_operators=4 if discovery else 0,
                total_search_budget=36,
                complexity_penalty=1e-9,
                maxsize=23,
                random_state=52,
            )
            est.fit(*train, validation_data=selection)
            est.save(path)
        est = RecursivePySRRegressor.load(path)
        tests = []
        for k, name in enumerate(("speed", "horizontal", "vertical")):
            x, y = samples(
                run, family, (5225 if args.composed_tests else 5222) + k, 1024, k
            )
            errors = est.predict(x) - y
            tests.append(
                {
                    "channel": name,
                    "cases": len(y),
                    "passed": int((np.abs(errors) <= 1e-9).sum()),
                    "max_abs_error": float(np.abs(errors).max()),
                    "rmse": float(np.sqrt(np.mean(errors**2))),
                }
            )
        tree = est.equations_[0]["tree"]
        reports.append(
            {
                "discovery": discovery,
                "equation": est.format_model(),
                "expanded_tree": expand(
                    tree, est.operator_library_, est.config["max_expanded_size"]
                ).pack(),
                "selected_calls": sum(n.kind == "learned" for n in tree.walk()),
                "unsupplied_candidates_with_calls": sum(
                    bool(c["used"]) and not c["supplied_guess"]
                    for h in est.discovery_history_
                    for c in h["candidates"]
                ),
                "total_search_iterations": 36,
                "evaluations": sum(h["evaluations"] for h in est.discovery_history_),
                "seconds": est.elapsed_seconds_,
                "held_out": tests,
            }
        )
        print(reports[-1]["equation"], tests, flush=True)
    report = {
        "revision": SOURCE_REV,
        "gps_member_sha256": digest,
        "train_seed": 5220,
        "selection_seed": 5221,
        "inputs": ["previous accuracy", "reported accuracy", "retention"],
        "reports": reports,
    }
    path = args.out / "results.json"
    if args.replay:
        if report != json.loads(path.read_text()):
            raise ValueError("frozen model replay differed")
    else:
        path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--composed-tests", action="store_true")
    experiment(p.parse_args())
