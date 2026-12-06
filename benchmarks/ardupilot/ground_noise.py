"""Calibrate process covariance at the 100 Hz operating point and validate on fresh priors."""

import argparse
import json
from pathlib import Path

import numpy as np
from cold_receiver import frozen
from covariance_prediction import context, oracle, predictor


def assess(args):
    run, digest = oracle(
        args.source,
        args.inventory,
        args.out / "native",
        dynamic_dt=True,
        dynamic_mode=True,
        gyro_noise=args.gyro_noise,
    )
    path = args.out / "results.json"
    rng = np.random.default_rng(6111)
    u = np.r_[context(rng), 0.01, 0]
    u[:4] = [1, 0, 0, 0]
    u[10] = 0.01
    if args.replay:
        model = json.loads(path.read_text())["model"]
    else:
        p, _ = run(u, np.zeros((24, 24)), 0.0)
        if np.any(p != np.diag(p.diagonal())):
            raise ValueError("noise is not diagonal")
        model = {
            "dt": 0.01,
            "diagonal": p.diagonal().tolist(),
            "gyro_noise": args.gyro_noise,
        }
    fit = predictor(frozen("057", "covariance.json"), fixed_noise=model)
    peak = 0.0
    bad = 0
    for j in range(512):
        u = np.r_[context(rng), 0.01, j % 2]
        u[10] = 0.01
        a = rng.normal(size=(24, 24))
        p = a @ a.T * 1e-6
        n, _ = run(u, p, 0.0)
        f, _ = fit(u[:-1], p, 0.0)
        if j % 2:
            f[12:15, :] = 0
            f[:, 12:15] = 0
        err = float(abs(n - f).max())
        bad += int(err > 1e-9)
        peak = max(peak, err)
    result = {
        "model": model,
        "native_adapter_hash": digest,
        "seed": 6111,
        "cases": 512,
        "max_error": peak,
        "failures": bad,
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
    p = argparse.ArgumentParser()
    for key in ("source", "inventory", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--gyro-noise", type=float, default=0.0001)
    p.add_argument("--replay", action="store_true")
    assess(p.parse_args())
