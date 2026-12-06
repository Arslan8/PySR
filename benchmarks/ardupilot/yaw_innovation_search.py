"""Compare primitive search and optional donor reuse on native yaw-fusion outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from cold_receiver import frozen
from mag_heading import quat, wrap
from yaw_fusion import oracle

from pysr.recursive import RecursivePySRRegressor
from pysr.recursive.expressions import Node, expand


def samples(native, seed, n, wide):
    rng = np.random.default_rng(seed)
    rows = []
    targets = []
    for j in range(n):
        yaw = rng.uniform(-np.pi, np.pi) if wide else rng.uniform(-1, 1)
        x = np.zeros(28)
        x[24:] = quat(0, 0, yaw)
        field = rng.normal(size=3)
        if not wide:
            field[0] = abs(field[0]) + 0.1
        decl = rng.uniform(-0.3, 0.3)
        r = np.r_[field, decl, 0.4, 300, j + 1, 1, 0, 0, 1]
        # The native conditioning guard returns before writing an innovation.
        marker = np.array([10.0, 0, 0, 0, 0])
        _, _, d = native(x, np.eye(24) * 0.01, r, marker)
        if d[0] == marker[0]:
            continue
        rows.append([yaw, field[0], field[1], decl])
        targets.append(d[0])
    return np.asarray(rows), np.asarray(targets)


def experiment(args):
    native, _ = oracle(args.source, args.inventory, args.out / "native")
    train = samples(native, 6011, 384, False)
    val = samples(native, 6012, 128, False)
    test = samples(native, 6013, 1024, True)
    donor = Node.unpack(frozen("058", "search.json")["reports"][-1]["tree"])
    reports = []
    for transfer in (False, True):
        path = args.out / ("recipient" if transfer else "primitive")
        if not args.replay:
            est = RecursivePySRRegressor(
                base_operators={2: ["+", "-", "*", "atan2"]},
                rounds=4,
                total_search_budget=80,
                random_state=60,
                max_learned_operators=5 if transfer else 0,
                complexity_penalty=1e-10,
                maxsize=19,
            )
            est.fit(
                *train, validation_data=val, operator_hints=(donor,) if transfer else ()
            )
            est.save(path)
        est = RecursivePySRRegressor.load(path)
        best = est.equations_[0]
        names = {
            k for k, v in est.provenance_.items() if v.get("source") == "operator_hint"
        }
        candidates = [
            c
            for h in est.discovery_history_
            for c in h["candidates"]
            if not c["supplied_guess"] and names.intersection(c["used"])
        ]
        pred = np.array([wrap(v) for v in est.predict(test[0])])
        errors = abs(pred - test[1])
        tree = best["tree"]
        reports.append(
            {
                "transfer": transfer,
                "equation": est.format_model(),
                "expanded_tree": expand(
                    tree, est.operator_library_, est.config["max_expanded_size"]
                ).pack(),
                "selected_donor_calls": sum(
                    v.kind == "learned" and v.value in names for v in tree.walk()
                ),
                "searched_candidates_using_donor": len(candidates),
                "example": candidates[0] if candidates else None,
                "description_length": best["description_length"],
                "max_error": float(errors.max()),
                "failures": int((errors > 1e-9).sum()),
                "iterations": sum(h["iterations"] for h in est.discovery_history_),
                "evaluations": sum(h["evaluations"] for h in est.discovery_history_),
                "seconds": est.elapsed_seconds_,
            }
        )
        print(reports[-1]["equation"], reports[-1]["failures"], flush=True)
    result = {"rows": [len(s[0]) for s in (train, val, test)], "reports": reports}
    path = args.out / "results.json"
    if args.replay:
        if json.loads(json.dumps(result)) != json.loads(path.read_text()):
            raise ValueError("different replay")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "inventory", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--replay", action="store_true")
    experiment(p.parse_args())
