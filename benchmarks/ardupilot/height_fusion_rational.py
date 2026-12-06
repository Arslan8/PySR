"""Fit whole scalar projections from the same seven anonymous numerical inputs."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from height_fusion_input import native_probe
from height_fusion_search import ATOL, COLUMNS, dataset

from pysr.recursive.rational import RationalMap, fit_rational


def run(source, inventory, out, replay):
    observe, digest = native_probe(source, inventory, out / "probe")
    x, y = dataset(observe, 4100, 384)
    v, t = dataset(observe, 4101, 128)
    models = out / "rational-models.json"
    if not replay:
        fitted = [
            asdict(fit_rational(x, y[:, i], validation_data=(v, t[:, i]), max_degree=2))
            for i in range(2)
        ]
        models.write_text(json.dumps(fitted, indent=2) + "\n")
    test, target = dataset(observe, 4102, 1024)
    results = []
    for i, packed in enumerate(json.loads(models.read_text())):
        error = RationalMap(**packed)(test) - target[:, i]
        results.append(
            {
                "target": ["gain", "posterior_state"][i],
                "passed_calls": int(np.count_nonzero(np.abs(error) <= ATOL)),
                "max_abs_error": float(np.max(np.abs(error))),
                "rmse": float(np.sqrt(np.mean(error**2))),
            }
        )
    result = {
        "columns": COLUMNS,
        "wrapper_sha256": digest,
        "atol": ATOL,
        "training_calls": 384,
        "selection_calls": 128,
        "test_calls": 1024,
        "results": results,
    }
    report = out / "rational-results.json"
    if replay:
        if result != json.loads(report.read_text()):
            raise RuntimeError("replay differs")
    else:
        report.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["source", "inventory", "out"]:
        p.add_argument(arg, type=Path)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    run(args.source, args.inventory, args.out, args.replay)
