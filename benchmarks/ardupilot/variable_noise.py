"""Measure process covariance at native IMU intervals and search its dependence on time."""

import argparse
import json
from pathlib import Path

import numpy as np
from cold_receiver import frozen
from covariance_prediction import calibrated_noise, context, oracle, predictor

from pysr.recursive import RecursivePySRRegressor


def experiment(args):
    setting = frozen("061", "noise.json")["model"]
    run, digest = oracle(
        args.source,
        args.inventory,
        args.out / "native",
        dynamic_dt=True,
        dynamic_mode=True,
        gyro_noise=setting["gyro_noise"],
    )
    model = calibrated_noise(frozen("057", "covariance.json"), setting)
    fit = predictor(model)
    rng = np.random.default_rng(6302)
    peak = 0.0
    failures = 0
    for i in range(2048):
        u = np.r_[context(rng), rng.uniform(0.004, 0.024), i % 2]
        u[10] = rng.uniform(0.001, 0.060)
        a = rng.normal(size=(24, 24))
        p = a @ a.T * 1e-5
        expected, _ = run(u, p, 0.0)
        got, _ = fit(u[:-1], p, 0.0)
        if u[-1]:
            got[12:15, :] = 0
            got[:, 12:15] = 0
        error = np.max(abs(expected - got))
        peak = max(peak, float(error))
        failures += bool(error > 1e-9)

    def sample(seed, n):
        g = np.random.default_rng(seed)
        x = g.uniform(0.25, 3, (n, 1))
        y = []
        p = np.zeros((24, 24))
        for row in x:
            u = np.r_[context(g), g.uniform(0.005, 0.020), 0]
            u[10] = row[0] * setting["dt"]
            v, _ = run(u, p, 0.0)
            y.append(v[9, 9] / setting["diagonal"][9])
        return x, np.array(y)

    train, val, test = [sample(6303 + i, n) for i, n in enumerate([256, 128, 1024])]
    fits = []
    for enabled in [False, True]:
        path = args.out / ("recursive" if enabled else "primitives")
        if not args.replay:
            est = RecursivePySRRegressor(
                base_operators={2: ["+", "-", "*", "/"]},
                rounds=4,
                total_search_budget=80,
                maxsize=19,
                max_learned_operators=5 if enabled else 0,
                random_state=63,
                complexity_penalty=1e-12,
            )
            est.fit(*train, validation_data=val)
            est.save(path)
        est = RecursivePySRRegressor.load(path)
        errors = abs(est.predict(test[0]) - test[1])
        fits.append(
            {
                "discovery": enabled,
                "equation": est.format_model(),
                "peak": float(errors.max()),
                "failures": int(np.count_nonzero(errors > 1e-9)),
                "learned_calls": sum(
                    k.kind == "learned" for k in est.equations_[0]["tree"].walk()
                ),
                "evaluations": sum(r["evaluations"] for r in est.discovery_history_),
            }
        )
    result = {
        "wrapper": digest,
        "cases": 2048,
        "failures": failures,
        "peak": peak,
        "searches": fits,
    }
    dest = args.out / "results.json"
    if args.replay:
        if json.loads(dest.read_text()) != result:
            raise ValueError("different replay")
    else:
        dest.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "inventory", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--replay", action="store_true")
    experiment(p.parse_args())
