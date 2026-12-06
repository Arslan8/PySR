"""Select and test a mixed-precision harmonic receiver model from native calls."""

import argparse
import json
from pathlib import Path

import numpy as np
from cold_receiver import frozen
from earth_rate_input import oracles

from pysr.recursive.harmonic import (
    HarmonicModel,
    RoundedPhaseModel,
    fit_rounded_quadrature,
)


def experiment(args):
    ((entry, native),) = oracles(args.source, args.inventory, args.out, versions=(2,))
    baseline = HarmonicModel.unpack(frozen("015", "results.json")["model"])
    rng = np.random.default_rng(5903)
    train, selection, test = np.split(
        rng.integers(-900000000, 900000001, 200 + 100 + 4096), [200, 300]
    )
    path = args.out / "results.json"
    if args.replay:
        saved = json.loads(path.read_text())
        cls = {"RoundedPhaseModel": RoundedPhaseModel, "HarmonicModel": HarmonicModel}[
            saved["selected_type"]
        ]
        model = cls.unpack(saved["model"])
    else:
        model = fit_rounded_quadrature(native, baseline, train, selection)
    ref = np.stack([native(int(x)) for x in test])
    report = {
        "seed": 5903,
        "calls": {"training": 201, "selection": 100, "test": 4096},
        "body_hash": entry["body_hash"],
        "model": model.pack(),
        "selected_type": type(model).__name__,
        "baseline_error": float(np.max(abs(baseline(test) - ref))),
        "test_error": float(np.max(abs(model(test) - ref))),
    }
    if args.replay:
        if json.loads(json.dumps(report)) != json.loads(path.read_text()):
            raise ValueError("different replay")
    else:
        path.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    if report["test_error"] > 1e-18:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "inventory", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--replay", action="store_true")
    experiment(p.parse_args())
