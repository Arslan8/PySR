"""Select compact numerical transition coefficients on native covariance calls."""

import argparse
import copy
import json
from fractions import Fraction
from pathlib import Path

import covariance_prediction as covariance
import numpy as np
from height_gate_attitude import CHECKS


def options():
    baseline = json.loads((CHECKS / "045/model.json").read_text())
    yield "original", baseline
    for denominator in [1, 2, 4, 8]:
        model = copy.deepcopy(baseline)
        for row in model["transition"]:
            row[2] = float(Fraction(row[2]).limit_denominator(denominator))
        yield str(denominator), model


def errors(native, candidates, seed):
    rng = np.random.default_rng(seed)
    predictors = [covariance.predictor(m) for _, m in candidates]
    worst = np.zeros(len(predictors))
    for _ in range(256):
        u = np.r_[covariance.context(rng), rng.uniform(0.005, 0.02), 0.0]
        a = rng.uniform(-0.01, 0.01, (24, 24))
        a[8] *= 10 ** rng.uniform(1, 4)
        p = a @ a.T
        truth, _ = native(u, p, 0)
        for i, predict in enumerate(predictors):
            got, _ = predict(u[:-1], p, 0)
            worst[i] = max(worst[i], np.max(abs(truth - got)))
    return worst.tolist()


def main(args):
    native, _ = covariance.oracle(
        args.source,
        args.inventory,
        args.out / "native",
        dynamic_dt=True,
        dynamic_mode=True,
    )
    candidates = list(options())
    score = errors(native, candidates, 5716)
    selected = int(np.argmin(score))
    label, model = candidates[selected]
    test = errors(native, candidates, 5717)
    report = {
        "selection_calls": 256,
        "test_calls": 256,
        "candidates": [k for k, _ in candidates],
        "selection_max_errors": score,
        "selected": label,
        "test_max_errors": test,
    }
    for name, data in (("model", model), ("results", report)):
        f = args.out / (name + ".json")
        if args.replay:
            if json.loads(f.read_text()) != data:
                raise ValueError("replay differs")
        else:
            f.write_text(json.dumps(data, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    main(p.parse_args())
