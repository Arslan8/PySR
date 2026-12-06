"""Fit and compose the native EKF2 strapdown state prediction on a bounded domain."""

import argparse
import ctypes as ct
import gzip
import hashlib
import json
from itertools import combinations_with_replacement
from pathlib import Path

import covariance_prediction as covariance
import mixed_fusion as fusion
import numpy as np
from covariance_input import definition
from height_gate_attitude import CHECKS
from native import compile_library
from run import SOURCE_REV

ATOL = 1e-9


def oracle(source, inventory, out, *, dynamic_dt=False):
    if json.loads((inventory / "inventory.json").read_text())["commit"] != SOURCE_REV:
        raise ValueError("unexpected inventory revision")
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    names = [
        "correctDeltaAngle(Vector3F &delAng, ftype delAngDT, uint8_t gyro_index)",
        "correctDeltaVelocity(Vector3F &delVel, ftype delVelDT, uint8_t accel_index)",
        "UpdateStrapdownEquationsNED()",
        "ConstrainStates()",
    ]
    members = []
    for name in names:
        (row,) = [r for r in rows if r["signature"] == "NavEKF2_core::" + name]
        members.append(definition(source, row).decode())
    (clamp,) = [
        r
        for r in rows
        if r["path"] == "libraries/AP_Math/AP_Math.cpp"
        and r["signature"].startswith("constrain_value_line(")
    ]
    base = source / "libraries/AP_NavEKF2"
    header = (base / "AP_NavEKF2_core.h").read_text().splitlines()
    text = Path(__file__).with_suffix(".cpp.in").read_text()
    for key, value in {
        "MEMBERS": "\n".join(members),
        "CLAMP": definition(source, clamp).decode(),
        "STATE": "\n".join(header[401:413]),
        "LIMITS": "\n".join(
            header[65:70]
            + [
                next(
                    l
                    for l in (base / "AP_NavEKF2_core.cpp").read_text().splitlines()
                    if l.startswith("#define GYRO_BIAS_LIMIT")
                )
            ]
        ),
    }.items():
        text = text.replace("@" + key + "@", value)
    text = text.replace("@AVERAGE@", "    c.dtEkfAvg=u[15];\n" if dynamic_dt else "")
    out.mkdir(exist_ok=True, parents=True)
    wrapper = out / "strapdown.cpp"
    wrapper.write_text(text)
    units = tuple(
        "AP_Math/" + name + ".cpp"
        for name in ("vector2", "vector3", "matrix3", "quaternion")
    )
    bind = compile_library(
        source,
        out,
        units,
        wrapper.resolve(),
        extra_flags=(
            "-DAP_INTERNALERROR_ENABLED=0",
            "-DAPM_BUILD_DIRECTORY=APM_BUILD_ArduCopter",
        ),
    )
    ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    step = bind("step", None, ptr, ptr, ptr, ct.c_bool)

    def observe(x, s, u, aided):
        if u.shape != ((16,) if dynamic_dt else (15,)):
            raise ValueError("unexpected strapdown input length")
        x, s = x.copy(), s.copy()
        step(x, s, u, aided)
        return x, s

    return observe, hashlib.sha256(text.encode()).hexdigest()


def initial(rng):
    x = rng.normal(0, 0.1, 28)
    x[12:15] = rng.uniform(0.95, 1.05, 3)
    x[24:] /= np.linalg.norm(x[24:])
    s = rng.normal(size=28)
    s[:9] = np.linalg.qr(rng.normal(size=(3, 3)))[0].ravel()
    return x, s


def excitation(rng):
    return np.r_[
        rng.uniform(-0.04, 0.04, 3),
        rng.uniform(-0.3, 0.3, 3),
        rng.uniform(0.004, 0.024, 2),
        rng.uniform(-0.0001, 0.0001, 3),
        rng.uniform(-0.001, 0.001, 3),
        rng.uniform(-0.03, 0.03),
    ]


def qbasis(q):
    return np.outer(q, q)[np.triu_indices(4)]


def correction_inputs(x, u):
    # Per-channel raw increment, gyro scale, integration interval, and bias.
    return np.column_stack(
        (
            u[:6],
            np.tile(x[12:15], 2),
            np.repeat(u[6:8], 3),
            np.r_[u[11:14], np.repeat(u[14], 3)],
        )
    )


def fit_corrections(inputs, outputs):
    terms = (
        [()]
        + [(i,) for i in range(4)]
        + list(combinations_with_replacement(range(4), 2))
    )
    channels = []
    for rows, target in zip(np.array(inputs).transpose(1, 0, 2), np.array(outputs).T):
        a = np.stack([np.prod(rows[:, term], axis=1) for term in terms], axis=1)
        scale = np.linalg.norm(a, axis=0)
        coef = np.linalg.lstsq(a / scale, target, rcond=None)[0] / scale
        channels.append(
            [
                [list(t), v]
                for t, v, norm in zip(terms, coef, scale)
                if abs(v) * norm > 1e-10
            ]
        )
    return channels


def increments(channels, x, u):
    rows = correction_inputs(x, u)
    return np.array(
        [
            sum(c * np.prod(row[t]) for t, c in terms)
            for row, terms in zip(rows, channels)
        ]
    )


def fit(observe):
    rng = np.random.default_rng(4600)
    rot, mats, filters, targets = [], [], [], []
    gravity = []
    inputs, outputs = [], []
    blend = []
    limit = []
    for _ in range(128):
        x, s = initial(rng)
        u = excitation(rng)
        s[9:12] *= 15
        y, t = observe(x, s, u, True)
        rot.append(qbasis(y[24:]))
        mats.append(t[:9])
        filters.extend(np.column_stack((s[9:12], t[17:20])))
        targets.extend(t[9:12])
        gravity.append(t[19] - (s[:9].reshape(3, 3).T @ t[25:])[2] / u[7])
        inputs.append(correction_inputs(x, u))
        outputs.append(t[22:28])
        delta = y[3:6] - x[3:6]
        blend.extend(((y[6:9] - x[6:9]) / u[7] - x[3:6]) / delta)
        yu, tu = observe(x, s, u, False)
        if np.linalg.norm(yu[3:5] - x[3:5]) < 0.99 * np.linalg.norm(delta[:2]):
            limit.append(
                tu[21] * np.linalg.norm(yu[3:5] - x[3:5]) / np.linalg.norm(delta[:2])
            )
    if not limit:
        raise ValueError("calibration failed to excite horizontal limiting")
    caps = []
    for sign in [-1, 1]:
        x, s = initial(rng)
        x[:24] = sign * 1e9
        u = np.zeros(15)
        u[6:8] = 0.01
        y, _ = observe(x, s, u, True)
        caps.append(y[:24].tolist())
    return {
        "matrix": np.linalg.lstsq(rot, mats, rcond=None)[0].tolist(),
        "filter": np.linalg.lstsq(filters, targets, rcond=None)[0].tolist(),
        "gravity": float(np.median(gravity)),
        "increment_models": fit_corrections(inputs, outputs),
        "blend": float(np.median(blend)),
        "horizontal_limit": float(np.median(limit)),
        "bounds": caps,
    }


def predictor(model):
    ops = fusion.MixedCorrection()

    def predict(x, s, u, aided):
        x, s = x.copy(), s.copy()
        prev = s[:9].reshape(3, 3).copy()
        calibrated = u.copy()
        bounds = np.array(model["bounds"])
        if len(u) == 16:
            ratio = u[15] / 0.01
            calibrated[11:15] /= ratio
            bounds[:, [9, 10, 11, 15]] *= ratio
        corrected = increments(model["increment_models"], x, calibrated)
        angle, dv = corrected[:3], corrected[3:]
        s[22:25] = angle
        s[25:] = dv
        a = angle - prev @ u[8:11] * u[6]
        norm = np.linalg.norm(a)
        q = x[24:]
        if norm >= np.finfo(np.float32).eps:
            q = ops.multiply(
                q, np.r_[np.cos(ops.rate * norm), a * np.sin(ops.rate * norm) / norm]
            )
        x[24:] = q / np.linalg.norm(q)
        s[:9] = qbasis(x[24:]) @ model["matrix"]
        change = prev.T @ dv
        change[2] += model["gravity"] * u[7]
        s[17:20] = change / u[7]
        s[9:12] = s[9:12] * model["filter"][0] + s[17:20] * model["filter"][1]
        s[20] = np.linalg.norm(s[9:12])
        s[21] = np.linalg.norm(s[9:11])
        if not aided and s[21] > model["horizontal_limit"]:
            change[:2] *= model["horizontal_limit"] / s[21]
        x[6:9] += (x[3:6] + model["blend"] * change) * u[7]
        x[3:6] += change
        x[:24] = np.clip(x[:24], *bounds)
        s[12:15] += angle
        s[15] += u[6]
        s[16] = max(s[16], x[8] + 0.2)
        return x, s

    return predict


def check_increments(observe, model):
    rng = np.random.default_rng(4605)
    worst = np.zeros(2)
    failures = np.zeros(2, dtype=int)
    for i in range(2048):
        x, s = initial(rng)
        u = excitation(rng)
        if i % 4 == 0:
            u[:6] = 0
        if i % 4 == 1:
            u[11:] = 0
        _, aux = observe(x, s, u, True)
        errors = np.max(
            np.abs(aux[22:] - increments(model["increment_models"], x, u)).reshape(
                2, 3
            ),
            axis=1,
        )
        worst = np.maximum(worst, errors)
        failures += errors > ATOL
    return {
        "seed": 4605,
        "calls": 2048,
        "failed_angle_velocity": failures.tolist(),
        "max_abs_angle_velocity": worst.tolist(),
    }


def assess(
    observe,
    predict,
    observe_cov,
    predict_cov,
    observe_fuse,
    seed,
    coupled,
    *,
    after_step=None,
):
    rng = np.random.default_rng(seed)
    model = fusion.MixedCorrection()
    wiring = json.loads((CHECKS / "044/wiring.json").read_text())
    worst = np.zeros(5)
    failures = 0
    first = None
    groups = np.zeros(8, dtype=int)
    for episode in range(32):
        xa, sa = initial(rng)
        xb, sb = xa.copy(), sa.copy()
        p = rng.normal(size=(24, 24))
        p = p @ p.T / 24
        scales = np.minimum(0.2, np.sqrt(0.1 * np.asarray(model.caps) / p.diagonal()))
        pa = pb = p * np.outer(scales, scales)
        ha = hb = 0.0
        for step in range(96):
            u = excitation(rng)
            aided = True if coupled else bool(rng.integers(2))
            ua, ub = u.copy(), u.copy()
            if coupled:
                ua[11:15] = np.r_[xa[9:12], xa[15]]
                ub[11:15] = np.r_[xb[9:12], xb[15]]
            xa, sa = observe(xa, sa, ua, aided)
            xb, sb = predict(xb, sb, ub, aided)
            diagnostic_error = 0.0
            exact = True
            if coupled:
                imu = np.zeros(19)
                imu[4:11] = u[:7]
                pa, ha = observe_cov(covariance.operating_point(imu, xa), pa, ha)
                pb, hb = predict_cov(covariance.operating_point(imu, xb), pb, hb)
                z = xa[3:9] + rng.normal(size=6) * rng.choice([0.2, 2, 10])
                noise = np.r_[rng.uniform(0.1, 4, 3), rng.uniform(1, 2)]
                mode = int(rng.integers(128))
                xa, pa, da = observe_fuse(xa, pa, z, np.r_[noise, sa[20]], mode)
                xb, pb, db = model.predict(
                    xb, pb, z, np.r_[noise, sb[20]], mode, wiring
                )
                diagnostic_error = np.max(np.abs(da - db))
                exact = np.array_equal(da[15:25], db[15:25])
                groups[int(da[15]) + 2 * int(da[16]) + 4 * int(da[17])] += 1
            if after_step is not None:
                after_step(episode, step, xa, xb)
            err = [
                np.max(np.abs(xa - xb)),
                np.max(np.abs(sa - sb)),
                np.max(np.abs(pa - pb)),
                abs(ha - hb),
                diagnostic_error,
            ]
            worst = np.maximum(worst, err)
            if not np.all(np.asarray(err) <= ATOL) or not exact:
                failures += 1
                if first is None:
                    first = {"episode": episode, "step": step, "errors": err}
    return {
        "seed": seed,
        "episodes": 32,
        "steps": 96,
        "failed_steps": failures,
        "first_failure": first,
        "max_abs_state_aux_cov_height_rate_fusion": worst.tolist(),
        "accepted_group_masks": groups.tolist() if coupled else None,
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
        path.write_text(json.dumps(fit(observe), indent=2, allow_nan=False) + "\n")
    frozen = json.loads(path.read_text())
    predict = predictor(frozen)
    cov, cov_hash = covariance.oracle(
        args.source, args.inventory, args.out / "covariance"
    )
    pred_cov = covariance.predictor(json.loads((CHECKS / "045/model.json").read_text()))
    fuse, fuse_hash = fusion.oracle(
        args.source, args.inventory, args.out / "fusion", motion=True
    )
    res = {
        "revision": SOURCE_REV,
        "hashes": [digest, cov_hash, fuse_hash],
        "atol": ATOL,
        "increments": check_increments(observe, frozen),
        "strapdown": assess(observe, predict, cov, pred_cov, fuse, 4603, False),
        "coupled": assess(observe, predict, cov, pred_cov, fuse, 4604, True),
    }
    report = args.out / "results.json"
    if args.replay:
        if json.loads(report.read_text()) != res:
            raise RuntimeError("replay differs")
    else:
        report.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
