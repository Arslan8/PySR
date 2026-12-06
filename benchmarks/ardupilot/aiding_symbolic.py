"""Search the native GPS readiness predicate from binary inputs and categorical mode."""

import argparse
import itertools
import json
from pathlib import Path

import aiding_entry
import numpy as np

from pysr.recursive import RecursivePySRRegressor
from pysr.recursive.expressions import expand


def design(rows):
    return np.column_stack((rows[:, :5], rows[:, 5, None] == np.arange(4))).astype(
        float
    )


def examples(native, seed, n):
    rng = np.random.default_rng(seed)
    rows = aiding_entry.rows(seed, n)
    # Mix saturated and randomly perturbed Boolean inputs, independently of labels.
    rows[: n // 2, :5] = rng.random((n // 2, 5)) < 0.85
    return design(rows), native(rows)[:, 0].astype(float)


def main(args):
    native, _ = aiding_entry.oracle(args.source, args.inventory, args.out / "native")
    train = examples(native, 5510, 768)
    val = examples(native, 5511, 256)
    rows = np.zeros((128, 13), np.uint32)
    rows[:, :6] = list(itertools.product(*([range(2)] * 5 + [range(4)])))
    records = []
    for discovery in (False, True):
        path = args.out / ("recursive" if discovery else "primitive")
        if not args.replay:
            model = RecursivePySRRegressor(
                base_operators={2: ["+", "-", "*"]},
                rounds=4,
                total_search_budget=80,
                maxsize=25,
                max_learned_operators=6 if discovery else 0,
                random_state=55,
                complexity_penalty=1e-9,
            )
            model.fit(*train, validation_data=val)
            model.save(path)
        model = RecursivePySRRegressor.load(path)
        y = native(rows)[:, 0]
        pred = model.predict(design(rows))
        tree = model.equations_[0]["tree"]
        records.append(
            {
                "discovery": discovery,
                "equation": model.format_model(),
                "tree": expand(
                    tree, model.operator_library_, model.config["max_expanded_size"]
                ).pack(),
                "selected_calls": sum(t.kind == "learned" for t in tree.walk()),
                "wrong_decisions": int(np.sum((pred > 0.5) != y)),
                "numeric_mismatches": int(
                    np.sum(~np.isclose(pred, y, atol=1e-9, rtol=0))
                ),
                "iterations": sum(r["iterations"] for r in model.discovery_history_),
                "evaluations": sum(r["evaluations"] for r in model.discovery_history_),
                "seconds": model.elapsed_seconds_,
            }
        )
        print(records[-1]["equation"], records[-1]["wrong_decisions"], flush=True)
    p = args.out / "results.json"
    result = {"cases": 128, "reports": records}
    if args.replay:
        if result != json.loads(p.read_text()):
            raise ValueError("replay differs")
    else:
        p.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    main(p.parse_args())
