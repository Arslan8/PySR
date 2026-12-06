"""Identify a parameterized congruence map from the native covariance prediction member."""

import argparse
import ctypes as ct
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from covariance_input import definition
from height_gate_attitude import CHECKS
from mixed_fusion import MixedCorrection, covariance_caps
from mixed_fusion import oracle as fusion_oracle
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.congruence import fit_congruence

N = 24
ATOL = 1e-9


def oracle(
    source, inventory, out, *, dynamic_dt=False, dynamic_mode=False, gyro_noise=None
):
    if json.loads((inventory / "inventory.json").read_text())["commit"] != SOURCE_REV:
        raise ValueError("incorrect inventory")
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as stream:
        rows = list(map(json.loads, stream))
    paths = source / "libraries"
    header = (paths / "AP_NavEKF2/AP_NavEKF2_core.h").read_text().splitlines()
    common = (paths / "AP_NavEKF/AP_NavEKF_core_common.h").read_text().splitlines()
    names = [
        "CovariancePrediction()",
        "CopyCovariances()",
        "ConstrainVariances()",
        "zeroRows(Matrix24 &covMat, uint8_t first, uint8_t last)",
        "zeroCols(Matrix24 &covMat, uint8_t first, uint8_t last)",
    ]
    bodies = []
    for name in names:
        (row,) = [r for r in rows if r["signature"] == "NavEKF2_core::" + name]
        bodies.append(definition(source, row).decode())
    (clamp,) = [
        r
        for r in rows
        if r["path"] == "libraries/AP_Math/AP_Math.cpp"
        and r["signature"].startswith("constrain_value_line(")
    ]
    text = Path(__file__).with_suffix(".cpp.in").read_text()
    for key, value in {
        "LIMIT": "\n".join(header[65:70]),
        "CLAMP": definition(source, clamp).decode(),
        "MEMBERS": "\n".join(bodies),
        "ZERO_RANGE": "\n".join(common[53:56]),
    }.items():
        text = text.replace("@" + key + "@", value)
    text = text.replace("@AVERAGE@", "    c.dtEkfAvg=u[19];\n" if dynamic_dt else "")
    if dynamic_mode:
        if not dynamic_dt:
            raise ValueError("dynamic mode needs an update interval")
        text = text.replace(
            "enum {AID_NONE,PV_AidingMode};", "enum {AID_NONE=1}; int PV_AidingMode=0;"
        )
        text = text.replace(
            "c.dtEkfAvg=u[19];", "c.dtEkfAvg=u[19]; c.PV_AidingMode=int(u[20]);"
        )
    if gyro_noise is not None:
        if not np.isfinite(gyro_noise) or not 0 <= gyro_noise <= 1:
            raise ValueError("gyro process noise outside [0,1]")
        text = text.replace(
            "NavEKF2_core c{};",
            f"NavEKF2_core c{{}}; c.config._gyroBiasProcessNoise={float(gyro_noise).hex()};",
        )
    out.mkdir(parents=True, exist_ok=True)
    wrapper = out / "propagation.cpp"
    wrapper.write_text(text)
    bind = compile_library(
        source,
        out,
        None,
        wrapper.resolve(),
        extra_flags=("-DAP_INTERNALERROR_ENABLED=0",),
    )
    ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    fn = bind("propagate", ct.c_double, ptr, ptr, ct.c_double)

    def observe(u, p, h):
        if u.shape != (19 + int(dynamic_dt) + int(dynamic_mode),):
            raise ValueError("unexpected covariance input length")
        p = p.copy()
        return p, fn(u, p, h)

    return observe, hashlib.sha256(text.encode()).hexdigest()


def context(rng):
    q = rng.normal(size=4)
    return np.r_[
        q / np.linalg.norm(q),
        rng.uniform(-0.04, 0.04, 3),
        rng.uniform(-0.3, 0.3, 3),
        rng.uniform(0.004, 0.024),
        rng.uniform(-0.001, 0.001, 3),
        rng.uniform(0.95, 1.05, 3),
        rng.uniform(-0.03, 0.03),
        rng.uniform(-12, 12),
    ]


def basis(u):
    # Independent quadratic coordinates on the unit-quaternion sphere.
    q = u[:4]
    orientation = np.r_[1, np.outer(q, q)[np.triu_indices(4)][:-1]]
    motion = np.r_[1, u[4:14], u[4:7] * u[14:17], u[17]]
    return np.outer(orientation, motion).ravel()


def fit(observe):
    rng = np.random.default_rng(4500)
    a, b, c, noise, height, rate = [], [], [], [], [], []
    zero = np.zeros((N, N))
    for _ in range(384):
        u = context(rng)
        h = rng.uniform(-12, 12)
        baseline, new_h = observe(u, zero, h)
        responses = []
        for j in range(N):
            prior = zero.copy()
            prior[j, j] = 1e-6
            out, _ = observe(u, prior, h)
            responses.append(out)
        f = fit_congruence(baseline, responses, 1e-6)
        a.append(basis(u))
        b.append(f.ravel())
        c.append([u[10] ** 2, u[10] ** 4])
        noise.append(baseline.ravel())
        height.append([h, u[10] * h, u[10] * u[18]])
        rate.append(new_h)

    def solve(x, y):
        x = np.asarray(x)
        scale = np.linalg.norm(x, axis=0)
        weights = np.linalg.lstsq(x / scale, y, rcond=None)[0] / scale[:, None]
        # Remove numerical coefficients below the scale of the rank-one probes.
        weights[np.abs(weights) < 1e-8] = 0
        return [
            [int(i), int(j), float(weights[i, j])] for i, j in zip(*np.nonzero(weights))
        ]

    return {
        "transition": solve(a, b),
        "noise": solve(c, noise),
        "height_rate": np.linalg.lstsq(height, rate, rcond=None)[0].tolist(),
    }


def calibrated_noise(model, calibration):
    """Rescale fitted power laws to an independent zero-prior observation."""
    coefs = np.asarray(model["noise"])
    original = np.zeros(N * N)
    for degree, slot, weight in coefs:
        original[int(slot)] += weight * calibration["dt"] ** (2 + 2 * int(degree))
    target = np.diag(calibration["diagonal"]).ravel()
    if np.any((original == 0) != (target == 0)):
        raise ValueError("calibration and fitted noise have different support")
    return {
        **model,
        "noise": [[i, j, w * (target[j] / original[j])] for i, j, w in model["noise"]],
    }


def predictor(model, *, fixed_noise=None, growth_guard=None):
    caps = json.loads((CHECKS / "040/model.json").read_text())["caps"]

    def unpack(key, count):
        m = np.zeros((count, N * N))
        for i, j, w in model[key]:
            m[i, j] = w
        return m

    transition = unpack("transition", len(basis(np.zeros(19))))
    noise = unpack("noise", 2)

    def predict(u, p, h):
        f = (basis(u) @ transition).reshape(N, N)
        if fixed_noise is None:
            q = (np.array([u[10] ** 2, u[10] ** 4]) @ noise).reshape(N, N)
        else:
            if u[10] != fixed_noise["dt"]:
                raise ValueError("fixed noise requires calibrated timestep")
            q = np.diag(fixed_noise["diagonal"])
        out = f @ p @ f.T + q
        if growth_guard:
            rows = growth_guard["indices"]
            if p.diagonal()[rows].sum() > growth_guard["last_propagating_sum"]:
                out[rows, :] = p[rows, :]
                out[:, rows] = p[:, rows]
        np.fill_diagonal(
            out,
            np.clip(
                out.diagonal(),
                0,
                covariance_caps(caps, u[19] if len(u) == 20 else 0.01),
            ),
        )
        return out, np.dot([h, u[10] * h, u[10] * u[18]], model["height_rate"])

    return predict


def assess(observe, predict, seed, episodes, steps):
    rng = np.random.default_rng(seed)
    worst = np.zeros(2)
    failures = 0
    first = None
    for ep in range(episodes):
        a = rng.normal(size=(N, N))
        scale = np.exp(rng.uniform(-7, 0, N))
        pa = pb = a @ a.T / N * np.outer(scale, scale)
        ha = hb = rng.uniform(-12, 12)
        for step in range(steps):
            u = context(rng)
            pa, ha = observe(u, pa, ha)
            pb, hb = predict(u, pb, hb)
            err = [np.max(np.abs(pa - pb)), abs(ha - hb)]
            worst = np.maximum(worst, err)
            if not np.all(np.array(err) <= ATOL):
                failures += 1
                if first is None:
                    first = {
                        "episode": ep,
                        "step": step,
                        "errors": err,
                        "entry": list(
                            map(
                                int,
                                np.unravel_index(np.argmax(np.abs(pa - pb)), pa.shape),
                            )
                        ),
                    }
    return {
        "seed": seed,
        "episodes": episodes,
        "steps": steps,
        "failures": failures,
        "max_abs_covariance_height_rate": worst.tolist(),
        "first_failure": first,
    }


def operating_point(imu, state):
    value = imu.copy()
    value[:4] = state[24:]
    value[11:18] = state[9:16]
    value[18] = state[5]
    return value


def coupled(observe, predict, fuse, seed=4503):
    model = MixedCorrection()
    wiring = json.loads((CHECKS / "044/wiring.json").read_text())
    rng = np.random.default_rng(seed)
    worst = np.zeros(4)
    failures = 0
    first = None
    groups = np.zeros(8, dtype=int)
    for episode in range(32):
        u = context(rng)
        x = np.zeros(28)
        x[24:] = u[:4]
        x[9:16] = u[11:18]
        x[3:9] = rng.uniform(-1, 1, 6)
        b = rng.normal(size=(N, N))
        p = b @ b.T / N
        scales = np.minimum(0.2, np.sqrt(0.1 * np.asarray(model.caps) / p.diagonal()))
        p *= np.outer(scales, scales)
        xa, pa, ha = x, p, 0.0
        xb, pb, hb = x.copy(), p.copy(), 0.0
        for step in range(96):
            imu = context(rng)

            pa, ha = observe(operating_point(imu, xa), pa, ha)
            pb, hb = predict(operating_point(imu, xb), pb, hb)
            mode = int(rng.integers(128))
            noise = np.r_[rng.uniform(0.1, 4, 3), rng.uniform(1, 2)]
            z = xa[3:9] + rng.normal(size=6) * rng.choice([0.2, 2, 10])
            xa, pa, da = fuse(xa, pa, z, noise, mode)
            xb, pb, db = model.predict(xb, pb, z, noise, mode, wiring)
            groups[int(da[15]) + 2 * int(da[16]) + 4 * int(da[17])] += 1
            err = [
                np.max(np.abs(xa - xb)),
                np.max(np.abs(pa - pb)),
                abs(ha - hb),
                np.max(np.abs(da - db)),
            ]
            worst = np.maximum(worst, err)
            if not np.all(np.array(err) <= ATOL) or not np.array_equal(
                da[15:25], db[15:25]
            ):
                failures += 1
                if first is None:
                    first = {"episode": episode, "step": step, "errors": err}
    return {
        "seed": seed,
        "episodes": 32,
        "steps": 96,
        "failures": failures,
        "first_failure": first,
        "accepted_group_masks": groups.tolist(),
        "max_abs_state_cov_height_rate_diagnostics": worst.tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["source", "inventory", "out"]:
        p.add_argument(key, type=Path)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    observe, digest = oracle(args.source, args.inventory, args.out)
    path = args.out / "model.json"
    if not args.replay:
        path.write_text(json.dumps(fit(observe), indent=2) + "\n")
    predict = predictor(json.loads(path.read_text()))
    fuse, fusion_digest = fusion_oracle(
        args.source, args.inventory, args.out / "fusion"
    )
    res = {
        "fusion_wrapper_sha256": fusion_digest,
        "coupled": coupled(observe, predict, fuse),
        "revision": SOURCE_REV,
        "wrapper_sha256": digest,
        "atol": ATOL,
        "training_calls": 384 * (N + 1),
        "independent": assess(observe, predict, 4501, 1024, 1),
        "rollout": assess(observe, predict, 4502, 32, 64),
    }
    report = args.out / "results.json"
    if args.replay:
        if json.loads(report.read_text()) != res:
            raise RuntimeError("replay differs")
    else:
        report.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
