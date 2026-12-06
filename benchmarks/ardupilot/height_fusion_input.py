"""Fit and challenge the aided barometer correction slice of native FuseVelPosNED."""

import argparse
import ctypes as ct
import gzip
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from covariance_input import definition
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.rational import RationalMap, fit_rational

ATOL = 1e-9


def native_probe(source, inventory, out):
    if json.loads((inventory / "inventory.json").read_text())["commit"] != SOURCE_REV:
        raise ValueError("inventory revision mismatch")
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))

    def member(name):
        (row,) = [r for r in rows if r["signature"] == "NavEKF2_core::" + name + "()"]
        return definition(source, row).decode(), row

    body, row = member("FuseVelPosNED")
    lines = body.splitlines()

    def segment(start, end):
        return "\n".join(lines[start - row["line"] : end - row["line"] + 1])

    (helper,) = [
        r
        for r in rows
        if r["path"] == "libraries/AP_Math/AP_Math.cpp"
        and r["signature"].startswith("constrain_value_line(")
    ]
    header = (source / "libraries/AP_NavEKF2/AP_NavEKF2_core.h").read_text()
    code = Path(__file__).with_name("height_fusion_probe.cpp.in").read_text()
    for key, value in {
        "LIMIT": "\n".join(header.splitlines()[65:70]),
        "CONSTRAIN": definition(source, helper).decode(),
        "SYMMETRY": member("ForceSymmetry")[0].replace("NavEKF2_core::", "", 1),
        "VARIANCES": member("ConstrainVariances")[0].replace("NavEKF2_core::", "", 1),
        "INNOVATION": segment(814, 828),
        "FUSION": segment(831, 887),
        "STATE": segment(890, 892),
    }.items():
        code = code.replace("@" + key + "@", value)
    out.mkdir(exist_ok=True, parents=True)
    wrapper = out / "height_slice.cpp"
    wrapper.write_text(code)
    bind = compile_library(
        source,
        out,
        None,
        wrapper.resolve(),
        extra_flags=("-DAP_INTERNALERROR_ENABLED=0",),
    )
    ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    call = bind(
        "observe", ct.c_bool, ptr, ptr, ptr, ct.c_double, ct.c_double, ct.c_uint
    )

    def observe(x, p, z, r, flags):
        x, p = x.copy(), p.copy()
        k = np.empty(24)
        healthy = call(x, p, k, z, r, flags)
        return x, p, k, healthy

    return observe, hashlib.sha256(code.encode()).hexdigest()


def sample(rng, regime):
    b = rng.normal(size=(24, 24))
    p = (b @ b.T) / 24
    # Cover covariance limits as well as nominal values.
    scale = np.exp(rng.uniform(-2, 2, 24))
    p *= np.outer(scale, scale)
    flags = int(rng.integers(4))
    if regime == "rejection":
        p[0, 0] = -1  # deliberately indefinite diagnostic control
    return rng.normal(0, 8, 24), p, rng.uniform(-20, 20), rng.uniform(0.05, 5), flags


def features(p, r):
    return np.column_stack((p[:, 8], np.full(24, p[8, 8]), np.full(24, r)))


def fit(observe):
    def batch(seed, n):
        rng = np.random.default_rng(seed)
        a, y = [], []
        for _ in range(n):
            x, p, z, r, _ = sample(rng, "nominal")
            k = observe(x, p, z, r, 0)[2]
            a.extend(features(p, r))
            y.extend(k)
        return np.asarray(a), np.array(y)

    model = fit_rational(
        *batch(4000, 96), validation_data=batch(4001, 32), max_degree=1
    )
    # Intervene on each flag with every gain excited, and on every diagonal
    # simultaneously with zero cross-covariance to expose clipping plateaus.
    rng = np.random.default_rng(4002)
    x, p, z, r, _ = sample(rng, "nominal")
    masks = [(observe(x, p, z, r, f)[2] != 0).tolist() for f in range(4)]
    caps = np.diag(observe(x, np.eye(24) * 1e12, z, 1e12, 0)[1]).tolist()
    # Fit the innovation sign and observation coordinates from native state changes.
    a, y = [], []
    for _ in range(160):
        x, p, z, r, _ = sample(rng, "nominal")
        post, _, k, ok = observe(x, p, z, r, 0)
        assert ok
        a.append([*x, z])
        y.append((post[8] - x[8]) / k[8])
    coeff = np.linalg.lstsq(a, y, rcond=None)[0]
    return {
        "gain": asdict(model),
        "masks": masks,
        "caps": caps,
        "correction": coeff.tolist(),
    }


def predict(model, x, p, z, r, flags):
    k = RationalMap(**model["gain"])(features(p, r)) * model["masks"][flags]
    delta = np.outer(k, p[8])
    healthy = bool(np.all(np.diag(delta) <= np.diag(p)))
    if healthy:
        residual = np.dot(model["correction"], [*x, z])
        x = x.copy()
        x[:3] = 0
        x += k * residual
        q = p - delta
        p = (q + q.T) * 0.5
        np.fill_diagonal(p, np.clip(p.diagonal(), 0, model["caps"]))
    return x, p, k, healthy


def evaluate(model, observe):
    report = {}
    for regime, seed in [("nominal", 4003), ("rejection", 4004)]:
        rng = np.random.default_rng(seed)
        worst = np.zeros(3)
        failures = accepted = 0
        by_flag = [0] * 4
        first = None
        for i in range(1024):
            args = sample(rng, regime)
            actual = observe(*args)
            pred = predict(model, *args)
            error = [float(np.max(np.abs(a - b))) for a, b in zip(actual[:3], pred[:3])]
            worst = np.maximum(worst, error)
            accepted += actual[3]
            by_flag[args[-1]] += 1
            if not np.all(np.asarray(error) <= ATOL) or actual[3] != pred[3]:
                failures += 1
                if first is None:
                    first = i
        report[regime] = {
            "seed": seed,
            "calls": 1024,
            "failures": failures,
            "accepted": accepted,
            "calls_per_flag": by_flag,
            "first_failure": first,
            "worst_abs_state_cov_gain": worst.tolist(),
        }
    rng = np.random.default_rng(4005)
    worst = np.zeros(3)
    first = None
    failures = decisions = 0
    for episode in range(32):
        x, p, *_ = sample(rng, "nominal")
        a, q = x.copy(), p.copy()
        for step in range(64):
            obs = rng.uniform(-20, 20), rng.uniform(0.05, 5), int(rng.integers(4))
            x, p, k, ok = observe(x, p, *obs)
            a, q, g, take = predict(model, a, q, *obs)
            error = [np.max(np.abs(u - v)) for u, v in ((x, a), (p, q), (k, g))]
            worst = np.maximum(worst, error)
            decisions += int(ok != take)
            if ok != take or not np.all(np.asarray(error) <= ATOL):
                failures += 1
                if first is None:
                    first = [episode, step]
    report["rollout"] = {
        "seed": 4005,
        "episodes": 32,
        "steps": 64,
        "failed_steps": failures,
        "decision_mismatches": decisions,
        "first_failure": first,
        "worst_abs_state_cov_gain": worst.tolist(),
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["source", "inventory", "out"]:
        parser.add_argument(key, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    observe, digest = native_probe(args.source, args.inventory, args.out)
    frozen = args.out / "model.json"
    if not args.replay:
        frozen.write_text(json.dumps(fit(observe), indent=2) + "\n")
    for regime, seed in [("nominal", 4003), ("rejection", 4004)]:
        x, p, z, r, flags = sample(np.random.default_rng(seed), regime)
        post, covariance, gain, healthy = observe(x, p, z, r, flags)
        capture = {
            "state": x,
            "covariance": p,
            "observation": z,
            "variance": r,
            "flags": flags,
            "post_state": post,
            "post_covariance": covariance,
            "gain": gain,
            "healthy": healthy,
        }
        path = args.out / (regime + ".npz")
        if args.replay:
            with np.load(path) as saved:
                if not all(np.array_equal(saved[k], v) for k, v in capture.items()):
                    raise RuntimeError("native transition differs")
        else:
            np.savez_compressed(path, **capture)
    results = {
        "revision": SOURCE_REV,
        "wrapper_sha256": digest,
        "atol": ATOL,
        "held_out": evaluate(json.loads(frozen.read_text()), observe),
    }
    encoded = json.dumps(results, indent=2) + "\n"
    target = args.out / "results.json"
    if args.replay:
        if encoded != target.read_text():
            raise RuntimeError("replay differs")
    else:
        target.write_text(encoded)
    print(encoded)
