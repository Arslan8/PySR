"""Replay native Euler yaw fusion with independent state and covariance."""

import argparse
import ctypes as ct
import gzip
import json
from pathlib import Path

import numpy as np
from cold_receiver import frozen
from covariance_input import definition
from initial_covariance import predict as initial_covariance
from mag_heading import angles, quat, rotate, wrap
from mixed_fusion import MixedCorrection
from native import compile_library

from pysr.recursive.expressions import Node, evaluate

SIG = "NavEKF2_core::fuseEulerYaw()"


def oracle(source, inventory, out, *, initialization=False):
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as f:
        entries = {e["signature"]: e for e in map(json.loads, f)}
    root = source / "libraries"
    header = (root / "AP_NavEKF2/AP_NavEKF2_core.h").read_text().splitlines()
    common = (root / "AP_NavEKF/AP_NavEKF_core_common.h").read_text().splitlines()
    names = [SIG] + [
        "NavEKF2_core::" + s
        for s in (
            "CovarianceInit()",
            "InitialGyroBiasUncertainty(void) const",
            "ForceSymmetry()",
            "ConstrainVariances()",
            "zeroRows(Matrix24 &covMat, uint8_t first, uint8_t last)",
            "zeroCols(Matrix24 &covMat, uint8_t first, uint8_t last)",
        )
    ]
    text = Path(__file__).with_suffix(".cpp.in").read_text()
    for k, v in {
        "INITIAL_ACCEL": next(
            line
            for line in (root / "AP_NavEKF2/AP_NavEKF2_core.cpp")
            .read_text()
            .splitlines()
            if line.startswith("#define INIT_ACCEL_BIAS_UNCERTAINTY ")
        ),
        "LIMIT": "\n".join(header[65:70]),
        "LAYOUT": "\n".join(header[401:413]),
        "ZERO": "\n".join(common[53:56]),
        "MEMBERS": "\n".join(definition(source, entries[s]).decode() for s in names),
    }.items():
        text = text.replace("@" + k + "@", v)
    out.mkdir(parents=True, exist_ok=True)
    path = out.resolve() / "yaw.cpp"
    path.write_text(text)
    bind = compile_library(
        source,
        out,
        tuple(
            "AP_Math/" + s + ".cpp"
            for s in ("AP_Math", "quaternion", "matrix3", "vector3", "vector2")
        ),
        path,
        extra_flags=(
            "-DAP_INTERNALERROR_ENABLED=0",
            "-DAPM_BUILD_DIRECTORY=APM_BUILD_ArduCopter",
        ),
    )
    a = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    if initialization:
        init = bind("initial_covariance", ct.c_double, a, a, ct.c_double)

        def initialize(z, p, opt):
            if z.shape != (5,) or p.shape != (24, 24):
                raise ValueError("invalid covariance initialization buffers")
            p = p.copy()
            opt = init(z, p, opt)
            return p, opt

        return initialize, entries["NavEKF2_core::CovarianceInit()"]["body_hash"]
    fn = bind("yaw", None, a, a, a, a)

    def run(x, p, r, d):
        if (x.shape, p.shape, r.shape, d.shape) != ((28,), (24, 24), (11,), (5,)):
            raise ValueError("invalid yaw input dimensions")
        x, p, d = x.copy(), p.copy(), d.copy()
        fn(x, p, r, d)
        return x, p, d

    return run, entries[SIG]["body_hash"]


def calibrate(run):
    x = np.zeros(28)
    x[24] = 1
    p = np.eye(24)
    # A level attitude with unit prior and unit measurement noise yields a half gain.
    # Infer gain from the linear response before measuring saturated corrections.
    obs = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 300.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    outputs = []
    for decl in (0.05, 1.0, -1.0, 2.0, -2.0):
        obs[3] = decl
        y, _, d = run(x, p, obs, np.zeros(5))
        outputs.append((d[0], y[2]))
    gain = -outputs[0][1] / outputs[0][0]
    return float(np.median(np.abs(np.array(outputs[1:])[:, 1] / gain)))


class Correction:
    def __init__(self, limit):
        self.limit = limit
        self.initial = frozen("060", "init.json")["model"]
        self.ops = MixedCorrection()
        self.innovation = Node.unpack(
            frozen("060", "search.json")["reports"][-1]["expanded_tree"]
        )

    def step(self, x, p, r, d, *, predicted_heading=False):
        x, p, d = x.copy(), p.copy(), d.copy()
        w, a, b, c = x[24:]
        rot = np.array(
            [
                [
                    w * w + a * a - b * b - c * c,
                    2 * (a * b - w * c),
                    2 * (a * c + w * b),
                ],
                [
                    2 * (a * b + w * c),
                    w * w - a * a + b * b - c * c,
                    2 * (b * c - w * a),
                ],
                [
                    2 * (a * c - w * b),
                    2 * (b * c + w * a),
                    w * w - a * a - b * b + c * c,
                ],
            ]
        )
        if abs(r[9]) < abs(r[10]):
            col = 0
            roll, pitch, yaw = angles(x[24:])
            field = rotate(quat(roll, pitch, 0), r[:3])
            num, den = rot[1, 0], rot[0, 0]
            dn, dd = rot[1], rot[0]
        else:
            col = 1
            num, den = -rot[0, 1], rot[1, 1]
            dn, dd = -rot[0], rot[1]
            roll = np.arcsin(np.clip(rot[2, 1], -1, 1))
            pitch = np.arctan2(-rot[2, 0], rot[2, 2])
            yaw = np.arctan2(num, den)
            cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
            field = (
                np.array(
                    [[cp, 0, sp], [sr * sp, cr, -sr * cp], [-cr * sp, sr, cr * cp]]
                )
                @ r[:3]
            )
        if den**2 <= np.float32(1e-6):
            return x, p, d
        # Right multiplication by a small body-frame rotation perturbs the selected column.
        axis = np.eye(3)[col]
        h = (den * np.cross(axis, dn) - num * np.cross(axis, dd)) / (den**2 + num**2)
        features = np.array([[yaw, field[0], field[1], r[3]]])
        innovation = (
            0.0
            if predicted_heading
            else wrap(evaluate(self.innovation, features, {})[0])
        )
        d[0] = innovation
        projected = p[:, :3] @ h
        noise = float(np.float32(r[4])) ** 2
        variance = h @ projected[:3]
        if noise + variance < noise:
            d[3] = 1
            p, _ = initial_covariance(
                np.array([0.5, 0.5, 1.0, 2.0, 0.01]), self.initial
            )
            return x, p, d
        gain = self.ops.gain(
            np.column_stack([projected, np.full(24, variance), np.full(24, noise)])
        )
        d[3] = 0
        d[1] = innovation**2 / (
            max(float(np.float32(0.01)) * int(r[5]), 1) ** 2 * (noise + variance)
        )
        d[2] = d[1] <= 1
        if r[7] and not d[2]:
            return x, p, d
        update = np.outer(gain, h @ p[:3])
        if np.any(update.diagonal() > p.diagonal()):
            d[3] = 1
            return x, p, d
        p -= update
        p = (p + p.T) * 0.5
        np.fill_diagonal(p, np.clip(p.diagonal(), 0, self.ops.caps))
        if r[8] == 1:
            p[12:15, :] = 0
            p[:, 12:15] = 0
        x[:3] = 0
        x[:24] -= gain * np.clip(innovation, -self.limit, self.limit)
        norm = np.linalg.norm(x[:3])
        if norm >= np.finfo(np.float32).eps:
            half = self.ops.rate * norm
            x[24:] = self.ops.multiply(
                x[24:], np.r_[np.cos(half), np.sin(half) * x[:3] / norm]
            )
        d[4] = r[6]
        return x, p, d


def assess(args):
    run, digest = oracle(args.source, args.inventory, args.out / "native")
    limit = calibrate(run)
    model = Correction(limit)
    rng = np.random.default_rng(6001)
    worst = np.zeros(3)
    bad = accepted = rejected = 0
    first = None
    skips_without_change = changed_posteriors = ground_overrides = 0
    for ep in range(64):
        x = rng.normal(0, 0.1, 28)
        x[24:] /= np.linalg.norm(x[24:])
        a = rng.normal(size=(24, 24))
        p = a @ a.T / 24
        scale = np.minimum(
            0.2, np.sqrt(0.2 * np.asarray(model.ops.caps) / p.diagonal())
        )
        p *= np.outer(scale, scale)
        native = fitted = (x, p, np.zeros(5))
        for j in range(32):
            r = np.r_[
                rng.normal(size=3),
                rng.uniform(-0.5, 0.5),
                rng.uniform(0.15, 0.6),
                rng.integers(80, 400),
                j + 1,
                rng.integers(2),
                ep % 2,
                rng.normal(size=2),
            ]
            old_x, old_p, old_d = native
            native = run(old_x, old_p, r, old_d)
            posterior_changed = np.any(old_x != native[0]) or np.any(old_p != native[1])
            changed_posteriors += int(posterior_changed)
            ground_overrides += int(
                not r[7] and not native[2][2] and native[2][4] == j + 1
            )
            skips_without_change += int(not posterior_changed and native[2][4] != j + 1)
            fitted = model.step(fitted[0], fitted[1], r, fitted[2])
            err = np.array([abs(a - b).max() for a, b in zip(native, fitted)])
            worst = np.maximum(worst, err)
            if not np.all(err <= 1e-9):
                bad += 1
                if first is None:
                    first = {
                        "episode": ep,
                        "frame": j,
                        "errors": err.tolist(),
                        "native": native[2].tolist(),
                        "fitted": fitted[2].tolist(),
                    }
            accepted += int(native[2][4] == j + 1)
            rejected += int(native[2][4] != j + 1)
    guards = []
    for selector in ((0, 1), (1, 0)):
        for offset in (0, 0.0005, 0.002):
            x = np.zeros(28)
            x[24:] = quat(0, 0, np.pi / 2 + offset)
            p = np.eye(24) * 0.01
            d = np.array([7.0, 8.0, 1.0, 1.0, 9.0])
            r = np.array([0.3, -0.6, 0.1, 0.2, 0.4, 300, 10, 0, 0, *selector])
            reference = run(x, p, r, d)
            candidate = model.step(x, p, r, d)
            guards.append(
                {
                    "selector": list(selector),
                    "offset": offset,
                    "early_return": bool(reference[2][0] == 7),
                    "max_error": float(
                        max(abs(a - b).max() for a, b in zip(reference, candidate))
                    ),
                }
            )
    # Trigger the native numerical-fault path, then continue from its new prior.
    x = np.zeros(28)
    x[24] = 1
    p = np.eye(24)
    p[2, 2] = -1
    r = np.array([1.0, 0.2, 0.3, 0.1, 0.4, 300, 20, 1, 0, 0, 1])
    native = fitted = (x, p, np.zeros(5))
    faults = []
    for j in range(2):
        r[6] += 1
        native = run(native[0], native[1], r, native[2])
        fitted = model.step(fitted[0], fitted[1], r, fitted[2])
        faults.append(
            {
                "bad_yaw": bool(native[2][3]),
                "last_update": int(native[2][4]),
                "max_error": float(
                    max(abs(a - b).max() for a, b in zip(native, fitted))
                ),
            }
        )
    report = {
        "fault_and_retry": faults,
        "body_hash": digest,
        "seed": 6001,
        "frames": 2048,
        "failed_frames": bad,
        "accepted": accepted,
        "changed_posteriors": changed_posteriors,
        "skipped_with_identical_posterior": skips_without_change,
        "ground_overrides": ground_overrides,
        "conditioning_probes": guards,
        "skipped": rejected,
        "max_errors": worst.tolist(),
        "first": first,
        "innovation_limit": limit,
    }
    path = args.out / "results.json"
    if args.replay:
        if report != json.loads(path.read_text()):
            raise ValueError("different replay")
    else:
        path.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    if (
        bad
        or any(row["max_error"] > 1e-9 for row in faults)
        or not ground_overrides
        or not accepted
        or not rejected
        or any(g["max_error"] > 1e-9 for g in guards)
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "inventory", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--replay", action="store_true")
    assess(parser.parse_args())
