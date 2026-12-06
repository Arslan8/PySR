"""Test source-guided numerical alternatives for the frozen startup angle equations."""

import argparse
import json
from itertools import product
from pathlib import Path

import bootstrap
import numpy as np
from height_gate_attitude import CHECKS
from mag_heading import quat


def orientation(acc, cutoff, policy):
    x, y, z = np.asarray(acc, dtype=np.float32).astype(float)
    length = (
        np.sqrt((x * x + y * y) + z * z)
        if policy[3] == "left"
        else np.sqrt(x * x + (y * y + z * z))
    )
    if length <= cutoff:
        return quat(0, 0, 0)
    if policy[0] == "divide":
        x, y, z = x / length, y / length, z / length
    elif policy[0] == "multiply":
        x, y, z = np.array([x, y, z]) * (1 / length)
    roll = np.arctan2(-y, -z)
    if policy[1] == "absolute-zero" and y == 0 and z == 0:
        roll = 0
    with np.errstate(invalid="ignore"):
        pitch = np.arcsin(x) if policy[2] == "asin" else np.arctan2(x, np.hypot(y, z))
    return quat(roll, pitch, 0)


def samples(observe, seed, n):
    rng = np.random.default_rng(seed)
    row = bootstrap.stream(rng, 1)
    for i in range(n):
        acc = rng.normal(size=3)
        acc[0] *= rng.choice([-1, 1]) * 10 ** rng.uniform(-2, 2)
        if i % 4 != 0:
            acc[1:] *= 10 ** rng.uniform(-12, -5)
        if i % 8 == 1:
            acc[1:] = np.copysign(0.0, acc[1:])
        row[0, 18:21] = acc
        yield acc, observe(row, 4)[0, 6:10]


def compare(data, cutoff, policy):
    errors = []
    invalid = 0
    for acc, ref in data:
        q = orientation(acc, cutoff, policy)
        if not np.isfinite(q).all():
            invalid += 1
            continue
        errors.append(float(np.max(np.abs(q - ref))))
    return {
        "policy": list(policy),
        "failures": invalid + sum(e > 1e-9 for e in errors),
        "invalid": invalid,
        "peak_finite_error": max(errors, default=None),
    }


def experiment(args):
    observe, digest = bootstrap.oracle(args.source, args.inventory, args.out / "native")
    cutoff = json.loads((CHECKS / "062/startup.json").read_text())["cutoff"]
    train = list(samples(observe, 6220, 512))
    trials = [
        compare(train, cutoff, p)
        for p in product(
            ["raw", "divide", "multiply"],
            ["signed", "absolute-zero"],
            ["atan2", "asin"],
            ["left", "right"],
        )
    ]
    best = min(trials, key=lambda r: (r["failures"], r["peak_finite_error"]))
    initial = min(
        (r for r in trials if r["policy"][3] == "left"),
        key=lambda r: (r["failures"], r["peak_finite_error"]),
    )
    original = compare(samples(observe, 6221, 4096), cutoff, initial["policy"])
    held = compare(samples(observe, 6222, 4096), cutoff, best["policy"])
    report = {
        "wrapper": digest,
        "selection": trials,
        "held_out": 4096,
        "first_trial": original,
        "result": held,
    }
    (args.out / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(held)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "inventory", "out"):
        p.add_argument(key, type=Path)
    experiment(p.parse_args())
