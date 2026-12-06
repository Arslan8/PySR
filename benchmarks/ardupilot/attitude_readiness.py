"""Measure the numerical tilt latch and yaw-reset request in native EKF2."""

import argparse
import ctypes as ct
import gzip
import json
from pathlib import Path

import numpy as np
from covariance_input import definition
from native import compile_library

from pysr.recursive import RecursivePySRRegressor
from pysr.recursive.expressions import evaluate, expand


def oracle(source, inventory, out):
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as f:
        rows = {r["signature"]: r for r in map(json.loads, f)}
    names = [
        "NavEKF2_core::checkAttitudeAlignmentStatus()",
        "NavEKF2_core::use_compass(void) const",
    ]
    out.mkdir(parents=True, exist_ok=True)
    wrapper = out.resolve() / "attitude.cpp"
    wrapper.write_text(
        Path(__file__)
        .with_suffix(".cpp.in")
        .read_text()
        .replace(
            "@MEMBERS@", "\n".join(definition(source, rows[s]).decode() for s in names)
        )
    )
    bind = compile_library(
        source,
        out,
        "AP_Math/vector3.cpp",
        wrapper,
        extra_flags=(
            "-DAP_INTERNALERROR_ENABLED=0",
            "-DAPM_BUILD_DIRECTORY=APM_BUILD_ArduCopter",
        ),
    )
    arr = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    f = bind("align", None, arr, arr, ct.c_uint)

    def run(raw):
        raw = np.ascontiguousarray(raw, dtype=float)
        if (
            raw.ndim != 2
            or raw.shape[1] != 14
            or not np.isin(raw[:, 12], [0, 1, 2]).all()
        ):
            raise ValueError("invalid readiness input")
        out = np.empty((len(raw), 5))
        f(raw, out, len(raw))
        return out

    return run, {s: rows[s]["body_hash"] for s in names}


def rows(seed, n):
    rng = np.random.default_rng(seed)
    r = rng.integers(2, size=(n, 14)).astype(float)
    scale = 10 ** rng.uniform(-4, 0.3, n)
    r[:, 0] = rng.uniform(0, 1, n) * scale
    r[:, 1:4] = rng.normal(size=(n, 3)) * scale[:, None]
    r[:, 4] = rng.uniform(0.002, 0.1, n)
    r[:, 12] = rng.integers(3, size=n)
    return r


def features(r):
    return np.column_stack((r[:, 0], np.linalg.norm(r[:, 1:4], axis=1), r[:, 4]))


def fit_logic(run):
    row = np.zeros((1, 14))
    lo, hi = 0.0, 1.0
    for _ in range(90):
        mid = (lo + hi) / 2
        row[0, 0] = mid
        if run(row)[0, 1]:
            lo = mid
        else:
            hi = mid
    # Finite-domain call observations, separately composable compass and flag rules.
    compass = {}
    for i in range(3):
        for mask in range(16):
            row[0, 9:12] = [(mask >> j) & 1 for j in range(3)]
            row[0, 12:] = [i, mask >> 3]
            compass[str(16 * i + mask)] = int(run(row)[0, 4])
    flags = {}
    for mask in range(64):
        low, tilt, yaw, mag, gps, use = [(mask >> j) & 1 for j in range(6)]
        row[:] = 0
        row[0, [0, 5, 6, 7, 8, 9]] = [0 if low else 1, tilt, yaw, mag, gps, use]
        flags[str(mask)] = run(row)[0, 1:4].astype(int).tolist()
    return {"first_unqualified": hi, "compass": compass, "flags": flags}


def predicted(r, logic, tree):
    r = np.asarray(r)
    val = evaluate(tree, features(r), {})
    result = np.empty((len(r), 5))
    for j, a in enumerate(r):
        idx = int(16 * a[12] + 8 * a[13] + 4 * a[11] + 2 * a[10] + a[9])
        use = logic["compass"][str(idx)]
        key = int(val[j] < logic["first_unqualified"]) + int(
            a[5] * 2 + a[6] * 4 + a[7] * 8 + a[8] * 16 + use * 32
        )
        result[j] = [val[j], *logic["flags"][str(key)], use]
    return result


def experiment(args):
    run, hashes = oracle(args.source, args.inventory, args.out / "native")
    logic = fit_logic(run)
    reports = []
    for discovery in (False, True):
        directory = args.out / ("recursive" if discovery else "primitive")
        if not args.replay:
            train, val = rows(5711, 512), rows(5712, 192)
            m = RecursivePySRRegressor(
                base_operators={2: ["+", "-", "*"]},
                rounds=4,
                total_search_budget=80,
                random_state=57,
                max_learned_operators=4 if discovery else 0,
                maxsize=24,
                complexity_penalty=1e-11,
            )
            m.fit(
                features(train),
                run(train)[:, 0],
                validation_data=(features(val), run(val)[:, 0]),
            )
            m.save(directory)
        m = RecursivePySRRegressor.load(directory)
        t = m.equations_[0]["tree"]
        t2 = expand(t, m.operator_library_, m.config["max_expanded_size"])
        r = rows(5713, 4096)
        ref = run(r)
        got = predicted(r, logic, t2)
        err = np.abs(ref - got)
        reports.append(
            {
                "discovery": discovery,
                "equation": m.format_model(),
                "tree": t2.pack(),
                "calls": sum(u.kind == "learned" for u in t.walk()),
                "failures": int(np.sum(~np.all(err <= 1e-9, axis=1))),
                "max_errors": err.max(axis=0).tolist(),
                "iterations": sum(e["iterations"] for e in m.discovery_history_),
                "evaluations": sum(e["evaluations"] for e in m.discovery_history_),
                "seconds": m.elapsed_seconds_,
            }
        )
        print(reports[-1]["equation"], reports[-1]["failures"], flush=True)
    report = {"hashes": hashes, "cases": 4096, "logic": logic, "reports": reports}
    dest = args.out / "results.json"
    if args.replay:
        if report != json.loads(dest.read_text()):
            raise ValueError("replay differs")
    else:
        dest.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    experiment(p.parse_args())
