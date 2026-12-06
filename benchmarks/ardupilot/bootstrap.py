"""Probe pinned native startup with fresh IMU streams and numerical reset results."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import imu_schedule
import numpy as np
from height_gate_attitude import CHECKS
from mag_heading import quat
from run import SOURCE_REV

from pysr.recursive import RecursivePySRRegressor
from pysr.recursive.expressions import Node, evaluate, expand


def oracle(source, inventory, out):
    bind, digest = imu_schedule.build_oracle(source, inventory, out, bootstrap=True)
    ptr = np.ctypeslib.ndpointer(np.float64, ndim=2, flags="C_CONTIGUOUS")
    fn = bind("startup", ct.c_bool, ptr, ct.c_uint, ct.c_uint, ptr)

    def observe(u, depth):
        u = np.ascontiguousarray(u, dtype=float)
        if u.ndim != 2 or u.shape[1] != 27 or not 1 <= depth <= 255:
            raise ValueError("invalid startup input dimensions")
        y = np.empty((len(u), 26 + 10 * depth))
        if not fn(u, len(u), depth, y):
            raise MemoryError("startup ring")
        return y

    return observe, digest


def stream(rng, n):
    return np.column_stack((imu_schedule.stream(rng, n), rng.normal(size=(n, 9))))


def features(a):
    x, y, z = a.astype(np.float32).astype(float).T
    return np.column_stack((x, y, z, np.hypot(y, z)))


def dataset(observe, seed, n):
    u = stream(np.random.default_rng(seed), n)
    q = np.array([observe(row[None], 3)[0, 6:10] for row in u])
    w, x, y, z = q.T
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    return features(u[:, 18:21]), np.column_stack((roll, pitch))


def calibrate(observe):
    row = stream(np.random.default_rng(6200), 1)
    lo, hi = 0, int(np.float32(1).view(np.uint32))
    while hi - lo > 1:
        mid = (lo + hi) // 2
        row[0, 18:21] = [0, np.uint32(mid).view(np.float32), 0]
        if np.any(observe(row, 3)[0, 7:10]):
            hi = mid
        else:
            lo = mid
    return float(np.uint32(lo).view(np.float32))


def predict(u, depth, fits, cutoff, slots, schedule_model):
    schedule = imu_schedule.predict(u[:, :18], depth, schedule_model)
    flags = schedule[:, [5, 5, 0, 5]].copy()
    flags[0, 0] = False
    flags[:, 1] = True
    accel = u[0, 18:21].astype(np.float32).astype(float)
    inputs = features(accel[None])
    angles = (
        [evaluate(Node.unpack(f["tree"]), inputs, {})[0] for f in fits]
        if np.linalg.norm(accel) > cutoff
        else [0.0, 0.0]
    )
    state = np.r_[quat(*angles, 0), u[0, 21:27]]
    output = state[slots[:22] + slots[22:] * depth]
    return np.column_stack((flags, np.broadcast_to(output, (len(u), len(output)))))


def experiment(args):
    observe, digest = oracle(args.source, args.inventory, args.out / "native")
    cutoff = calibrate(observe)
    train, val, test = [
        dataset(observe, 6200 + i, n) for i, n in [(1, 384), (2, 128), (3, 1024)]
    ]
    report = {
        "revision": SOURCE_REV,
        "wrapper": digest,
        "cutoff": cutoff,
        "fits": [],
        "episodes": [],
    }
    for disc in [False, True]:
        for j, name in enumerate(["roll", "pitch"]):
            path = args.out / (("recursive-" if disc else "primitive-") + name)
            if not args.replay and not args.frozen:
                model = RecursivePySRRegressor(
                    base_operators={2: ["+", "-", "*", "atan2"]},
                    rounds=4,
                    total_search_budget=80,
                    maxsize=17,
                    max_learned_operators=5 if disc else 0,
                    random_state=62,
                    complexity_penalty=1e-10,
                )
                model.fit(
                    train[0], train[1][:, j], validation_data=(val[0], val[1][:, j])
                )
                model.save(path)
            model = RecursivePySRRegressor.load(path)
            error = np.abs(model.predict(test[0]) - test[1][:, j])
            report["fits"].append(
                {
                    "discovery": disc,
                    "target": name,
                    "equation": model.format_model(),
                    "tree": expand(
                        model.equations_[0]["tree"],
                        model.operator_library_,
                        model.config["max_expanded_size"],
                    ).pack(),
                    "learned_calls": sum(
                        n.kind == "learned" for n in model.equations_[0]["tree"].walk()
                    ),
                    "max_error": float(error.max()),
                    "failures": int(sum(error > 1e-9)),
                    "evaluations": sum(
                        r["evaluations"] for r in model.discovery_history_
                    ),
                    "seconds": model.elapsed_seconds_,
                }
            )
            print(report["fits"][-1], flush=True)
    rng = np.random.default_rng(6204)
    m = json.loads((CHECKS / "048/model.json").read_text())
    slots = json.loads((CHECKS / "062/history.json").read_text())["slots"]
    for i in range(48):
        depth = [2, 4, 13][i % 3]
        u = stream(rng, 96)
        if i % 8 == 0:
            u[0, 18:21] = 0
        elif i % 8 in [1, 2]:
            u[0, 18:21] = [
                0,
                np.nextafter(np.float32(cutoff), np.float32(np.inf))
                if i % 8 == 2
                else cutoff,
                0,
            ]
        a = observe(u, depth)
        b = predict(u, depth, report["fits"][2:], cutoff, slots, m)
        err = float(np.max(np.abs(a[:, 4:] - b[:, 4:])))
        report["episodes"].append(
            {
                "episode": i,
                "depth": depth,
                "first_ready": int(np.flatnonzero(a[:, 0])[0]),
                "wrong_ready": int(sum(b[:, 0] != a[:, 0])),
                "wrong_emission": int(sum(b[:, 2] != a[:, 2])),
                "wrong_initialized": int(sum(a[:, 1] != 1)),
                "wrong_filled": int(sum(b[:, 3] != a[:, 3])),
                "every_input_control": int(
                    sum((np.arange(len(u)) >= max(1, depth - 2)) != a[:, 0])
                ),
                "max_output_error": err,
            }
        )
    # Adversarial orientations can expose rounding lost in a random split.
    row = stream(np.random.default_rng(6205), 1)
    edges = []
    for sign in [-1.0, 1.0]:
        for transverse in [0.0, -0.0, 1.0e-10, 1.0e-9, 1.0e-8, 1.0e-7, 1.0e-6]:
            row[0, 18:21] = [sign, transverse, -transverse]
            a = observe(row, 4)
            b = predict(row, 4, report["fits"][2:], cutoff, slots, m)
            edges.append(
                {
                    "acceleration": row[0, 18:21].tolist(),
                    "native": a[0, 6:10].tolist(),
                    "fitted": b[0, 6:10].tolist() if np.isfinite(b).all() else None,
                    "max_error": float(np.max(np.abs(a - b)))
                    if np.isfinite(b).all()
                    else None,
                }
            )
    report["pole_challenge"] = edges
    dest = args.out / "results.json"
    if args.replay:
        if json.loads(dest.read_text()) != report:
            raise ValueError("startup replay differs")
    else:
        dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "inventory", "out"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--frozen",
        action="store_true",
        help="Evaluate existing saved searches without refitting",
    )
    p.add_argument("--replay", action="store_true")
    experiment(p.parse_args())
