"""Run four matched-iteration arms; only the runner sees the test partition."""

import argparse
import gzip
import json
import time
import traceback
from pathlib import Path

import numpy as np

from pysr.recursive import RecursivePySRRegressor
from pysr.recursive.expressions import dependencies


def observations(target, seed, noise):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.5, 1.5, (360, 3))
    a, b, c = X.T
    if target == "repeated":
        y = a**4 + b**4
    elif target == "nested":
        y = ((a * a + a) ** 2 + (b * b + b) ** 2) ** 2
    else:
        y = a - b * c
    return X, y + rng.normal(0, noise, len(y))


def run(output, targets, modes, seeds, budget, rounds, noise):
    failures = []
    output.mkdir(exist_ok=True, parents=True)
    for target in targets:
        for seed in seeds:
            X, y = observations(target, seed, noise)
            for mode in modes:
                path = output / f"{target}-{mode}-{seed}"
                cfg = {
                    "base_operators": {2: ["+", "-", "*"]},
                    "total_search_budget": budget,
                    "rounds": 1 if mode == "ordinary" else rounds,
                    "max_learned_operators": 0
                    if mode in ("ordinary", "restart")
                    else 6,
                    "max_operator_depth": 1 if mode == "one" else 3,
                    "random_state": seed,
                }
                report = {
                    "target": target,
                    "mode": mode,
                    "seed": seed,
                    "noise": noise,
                    "config": cfg,
                }
                start = time.monotonic()
                try:
                    model = RecursivePySRRegressor(**cfg).fit(
                        X[:200], y[:200], validation_data=(X[200:280], y[200:280])
                    )
                    model.save(path)
                    tree = model.equations_[0]["tree"]
                    used = dependencies([tree], model.operator_library_)
                    searched = [
                        model.operator_library_[k].depth
                        for event in model.discovery_history_
                        for row in event["candidates"]
                        if not row["supplied_guess"]
                        for k in row["used"]
                    ]
                    report.update(
                        test_mse=float(
                            np.mean((model.predict(X[280:]) - y[280:]) ** 2)
                        ),
                        fit_seconds=model.elapsed_seconds_,
                        iterations=sum(
                            r["iterations"] for r in model.discovery_history_
                        ),
                        evaluation_count=sum(
                            r["evaluations"] for r in model.discovery_history_
                        ),
                        expression=model.export_model(),
                        used=len(used),
                        accepted=len(
                            {
                                d["name"]
                                for e in model.discovery_history_
                                for d in e["decisions"]
                                if d["status"] == "accepted"
                            }
                        ),
                        used_depth=max(
                            (model.operator_library_[k].depth for k in used), default=0
                        ),
                        novel_search_depth=max(searched, default=0),
                        **{
                            k: model.equations_[0][k]
                            for k in (
                                "description_length",
                                "expanded_size",
                                "compressed_size",
                            )
                        },
                    )
                    # Keep every decision, seed and candidate ID for inspection.
                    raw = path / "model.json"
                    with gzip.open(path / "model.json.gz", "wb") as stream:
                        stream.write(raw.read_bytes())
                    raw.unlink()
                except Exception as exc:  # noqa: BLE001 - record each failed arm and fail the suite below.
                    report.update(
                        failure=repr(exc), elapsed_seconds=time.monotonic() - start
                    )
                    failures.append(str(path))
                    traceback.print_exc()
                finally:
                    path.mkdir(exist_ok=True)
                    (path / "result.json").write_text(json.dumps(report, indent=2))
                    print(json.dumps(report), flush=True)

    if failures:
        raise RuntimeError(f"Failed runs: {failures}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--targets",
        nargs="+",
        choices=["repeated", "nested", "control"],
        default=["repeated", "nested", "control"],
    )
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["ordinary", "restart", "one", "recursive"],
        default=["ordinary", "restart", "one", "recursive"],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--budget", type=int, default=60)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--noise", type=float, default=0.0)
    run(**vars(p.parse_args()))
