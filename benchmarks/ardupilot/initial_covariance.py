"""Identify the initial covariance diagonal and optical-flow variance from calls."""

import argparse
import json
from pathlib import Path

import numpy as np


def fit(native):
    # Perturb one coordinate at a time to identify its output slots.
    # A second perturbation separates linear from squared responses.
    baseline, opt = native(np.zeros(5), np.ones((24, 24)), 3)
    terms = []
    for idx, row in enumerate(np.eye(5)):
        delta = (native(row, baseline, 1)[0] - baseline).diagonal()
        twice = (native(2 * row, baseline, 2)[0] - baseline).diagonal()
        for j in np.flatnonzero(delta):
            power = 1 if twice[j] == 2 * delta[j] else 2
            if abs(twice[j] - delta[j] * 2**power) > 1e-12:
                raise ValueError("unsupported covariance response")
            terms.append([int(j), idx, power, float(delta[j])])
    return {"offset": baseline.diagonal().tolist(), "terms": terms, "optical_flow": opt}


def predict(z, model):
    z = np.asarray(z).copy()
    z[:4] = z[:4].astype(np.float32)
    diag = np.asarray(model["offset"]).copy()
    for j, i, power, weight in model["terms"]:
        diag[j] += weight * z[i] ** power
    return np.diag(diag), model["optical_flow"]


def assess(args):
    from yaw_fusion import oracle

    init, digest = oracle(
        args.source, args.inventory, args.out / "native", initialization=True
    )
    path = args.out / "results.json"
    model = json.loads(path.read_text())["model"] if args.replay else fit(init)
    rng = np.random.default_rng(6004)
    peak = 0.0
    bad = 0
    for _ in range(1024):
        z = np.r_[rng.uniform(0.01, 5, 4), rng.uniform(0.002, 0.05)]
        a, t = init(z, rng.normal(size=(24, 24)), rng.normal())
        b, u = predict(z, model)
        err = max(float(abs(a - b).max()), abs(t - u))
        peak = max(peak, err)
        bad += int(err > 1e-12)
    result = {
        "model": model,
        "body_hash": digest,
        "seed": 6004,
        "cases": 1024,
        "failures": bad,
        "max_error": peak,
    }
    if args.replay:
        if result != json.loads(path.read_text()):
            raise ValueError("different replay")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "inventory", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--replay", action="store_true")
    assess(p.parse_args())
