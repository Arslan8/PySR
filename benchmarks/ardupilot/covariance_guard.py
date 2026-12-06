"""Infer the freeze boundary on horizontal position variance and test dense priors."""

import argparse
import json
from pathlib import Path

import numpy as np
from cold_receiver import frozen
from covariance_prediction import context, oracle, predictor


def fit(native):
    u = np.r_[context(np.random.default_rng(6118)), 0.01, 0]
    u[10] = 0.01
    prior = np.full((24, 24), 0.0001) + np.eye(24) * 0.0005

    # The probe varies the two horizontal position variances together. Detect
    # newly invariant rows rather than using a particular covariance output entry.
    def invariant(total):
        p = prior.copy()
        p[6, 6] = p[7, 7] = total / 2
        n, _ = native(u, p, 0)
        return np.all(n == p, axis=1)

    lo, hi = np.array([1.0, 1e6]).view(np.int64)
    before = invariant(lo.view(np.float64))
    after = invariant(hi.view(np.float64))
    indices = np.flatnonzero(after & ~before)
    if not indices.size:
        raise ValueError("no newly invariant rows")
    while hi - lo > 1:
        mid = lo + (hi - lo) // 2
        if invariant(mid.view(np.float64))[indices].all():
            hi = mid
        else:
            lo = mid
    return {
        "indices": indices.tolist(),
        "last_propagating_sum": float(lo.view(np.float64)),
    }


def assess(args):
    native, digest = oracle(
        args.source,
        args.inventory,
        args.out / "native",
        dynamic_dt=True,
        dynamic_mode=True,
        gyro_noise=0.0001,
    )
    path = args.out / "results.json"
    guard = json.loads(path.read_text())["model"] if args.replay else fit(native)
    opts = {"fixed_noise": frozen("061", "noise.json")["model"]}
    guarded = predictor(frozen("057", "covariance.json"), growth_guard=guard, **opts)
    plain = predictor(frozen("057", "covariance.json"), **opts)
    rng = np.random.default_rng(6119)
    bad = wrong = 0
    peak = 0
    threshold = guard["last_propagating_sum"]
    for j in range(1024):
        a = rng.normal(size=(24, 24))
        p = a @ a.T * 1e-6
        total = rng.choice(
            [
                np.nextafter(threshold, 0),
                threshold,
                np.nextafter(threshold, np.inf),
                rng.uniform(100, 30000),
            ]
        )
        p[6, 6] = total * rng.uniform(0.05, 0.95)
        p[7, 7] = total - p[6, 6]
        u = np.r_[context(rng), 0.01, 0]
        u[10] = 0.01
        ref, _ = native(u, p, 0)
        f, _ = guarded(u[:-1], p, 0)
        baseline, _ = plain(u[:-1], p, 0)
        err = float(abs(ref - f).max())
        peak = max(peak, err)
        bad += int(err > 1e-9)
        wrong += int(abs(ref - baseline).max() > 1e-9)
    report = {
        "native_hash": digest,
        "model": guard,
        "seed": 6119,
        "cases": 1024,
        "failures": bad,
        "control_failures": wrong,
        "max_error": peak,
    }
    if args.replay:
        if report != json.loads(path.read_text()):
            raise ValueError("different replay")
    else:
        path.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    if bad or not wrong:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "inventory", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--replay", action="store_true")
    assess(p.parse_args())
