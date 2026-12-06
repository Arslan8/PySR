"""Compare ordinary and recursive PySR from separate checkouts on identical data."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["ordinary", "recursive", "proposals"])
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    sys.path[:0] = [str(checkout), str(ROOT / "pysr"), str(ROOT / "examples")]
    # Shared benchmark infrastructure: primitive Julia code, tree reader and scorer.
    # Its "from pysr import PySRRegressor" resolves to the specified checkout.
    from recursive import tensor_backend
    from recursive.driver import fingerprint, versions
    from recursive.expressions import description_length, render, size
    from recursive.tensor import evaluate_tensor
    from recursive.vector_search import propose
    from vector_correlation import pairs

    import pysr

    assert Path(pysr.__file__).resolve().parent == checkout / "pysr"

    train, validation, test = [
        pairs(seed, n, lengths)
        for seed, n, lengths in [
            (11, 96, [5, 8, 12]),
            (12, 48, [5, 8, 12]),
            (13, 128, [7, 16]),
        ]
    ]
    shifted = [(3 * a + 9, 0.4 * b - 7, y) for a, b, y in test]
    ops = {1: ["mean", "sum", "sqrt"], 2: ["+", "-", "*", "/"]}
    cfg = {"base_operators": ops, "maxsize": 48}
    scale = np.mean([y.item() ** 2 for _, _, y in validation])

    def loss(tree, rows):
        with np.errstate(all="ignore"):
            errors = []
            for a, b, y in rows:
                pred = evaluate_tensor(tree, (a, b), {}, 1_000_000, vector=True)
                if pred is None or pred.shape != y.shape:
                    return np.inf
                errors.append((pred.item() - y.item()) ** 2)
            return np.mean(errors)

    header = {
        "arm": args.arm,
        "checkout": str(checkout),
        "commit": subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
        "versions": versions(),
        "iterations": 0 if args.arm == "proposals" else args.iterations,
        "splits": [
            fingerprint(*(v for row in rows for v in row))
            for rows in [train, validation, test]
        ],
        "runs": [],
    }
    for seed in args.seeds:
        stats = {}
        started = perf_counter()
        if args.arm == "recursive":
            from pysr.recursive import RecursiveVectorPySRRegressor

            fitted = RecursiveVectorPySRRegressor(
                **cfg, random_state=seed, rounds=4, total_search_budget=args.iterations
            )
            fitted.fit(train, validation_data=validation)
            seconds = perf_counter() - started
            row = fitted.equations_[0]
            length = row["description_length"]
            expanded = row["expanded_size"]
            equation = fitted.format_model()
            stats["evaluations"] = sum(
                e["evaluations"] for e in fitted.discovery_history_
            )
            stats["proposal_evaluations"] = fitted.discovery_history_[0][
                "proposal_evaluations"
            ]
            predict = fitted.predict
        else:
            if args.arm == "ordinary":
                X = np.empty((len(train), 2), dtype=object)
                y = np.empty(len(train), dtype=object)
                for i, (a, b, target) in enumerate(train):
                    X[i, 0], X[i, 1], y[i] = a, b, target
                generated = tensor_backend.search(
                    X,
                    y,
                    primitives=ops,
                    active=[],
                    library={},
                    guesses=[],
                    iterations=args.iterations,
                    seed=seed,
                    precision=64,
                    maxsize=48,
                    statistics=stats,
                    limit=1_000_000,
                )
                candidates = {t for t, _ in generated}
                stats["proposal_evaluations"] = 0
            else:
                candidates, stats["proposal_evaluations"] = propose(
                    train, ops, 8, 2, 48
                )
                stats["evaluations"] = 0
            scored = []
            for tree in candidates:
                if np.isfinite(loss(tree, train)):
                    objective = loss(
                        tree, validation
                    ) / scale + 0.001 * description_length([tree], {})
                    if np.isfinite(objective):
                        scored.append((objective, tree.key, tree))
            if not scored:
                header["runs"].append(
                    {"seed": seed, "failure": "no finite validation candidate", **stats}
                )
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(header, indent=2) + "\n")
                continue
            _, _, tree = min(scored)
            seconds = perf_counter() - started
            length = description_length([tree], {})
            expanded = size(tree, {})
            equation = render(tree)

            def predict(a, b, tree=tree):
                return evaluate_tensor(tree, (a, b), {}, 1_000_000, vector=True)

        result = {
            "seed": seed,
            "seconds": seconds,
            "equation": equation,
            "description_length": length,
            "expanded": expanded,
            **stats,
        }
        for name, rows in [("test", test), ("shifted", shifted)]:
            errors = []
            with np.errstate(all="ignore"):
                for a, b, y in rows:
                    try:
                        value = predict(a, b)
                    except ValueError as exc:
                        if "invalid tensor model evaluation" not in str(exc):
                            raise
                        value = None
                    if (
                        value is not None
                        and value.shape == y.shape
                        and np.isfinite(value).all()
                    ):
                        errors.append(value.item() - y.item())
            result[name + "_valid"] = len(errors)
            result[name + "_rmse"] = (
                float(np.sqrt(np.mean(np.square(errors))))
                if len(errors) == len(rows)
                else None
            )
        header["runs"].append(result)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(header, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
