"""Identify and replay the native delayed-to-current EKF2 output observer."""

import argparse
import ctypes as ct
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import strapdown
from covariance_input import definition
from height_gate_attitude import CHECKS
from mixed_fusion import MixedCorrection
from native import compile_library
from run import SOURCE_REV
from strapdown import ATOL, excitation, increments, initial, qbasis


def oracle(source, inventory, out, *, dynamic_dt=False):
    if json.loads((inventory / "inventory.json").read_text())["commit"] != SOURCE_REV:
        raise ValueError("unexpected inventory revision")
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    names = [
        "correctDeltaAngle(Vector3F &delAng, ftype delAngDT, uint8_t gyro_index)",
        "correctDeltaVelocity(Vector3F &delVel, ftype delVelDT, uint8_t accel_index)",
        "calcOutputStates()",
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
    header = (
        (source / "libraries/AP_NavEKF2/AP_NavEKF2_core.h").read_text().splitlines()
    )
    text = Path(__file__).with_suffix(".cpp.in").read_text()
    for key, val in {
        "STATE": "\n".join(header[401:413]),
        "OUTPUT": "\n".join(header[419:424]),
        "IMU": "\n".join(header[425:434]),
        "CLAMP": definition(source, clamp).decode(),
        "MEMBERS": "\n".join(members),
    }.items():
        text = text.replace("@" + key + "@", val)
    text = text.replace("@DYNAMIC_DT@", "    c.dtEkfAvg=u[18];\n" if dynamic_dt else "")
    out.mkdir(exist_ok=True, parents=True)
    wrapper = out / "observer.cpp"
    wrapper.write_text(text)
    units = tuple(
        "AP_Math/" + k + ".cpp" for k in ("vector2", "vector3", "matrix3", "quaternion")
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
    fn = bind(
        "step",
        None,
        ptr,
        ptr,
        ptr,
        ptr,
        ct.c_uint,
        ct.c_uint,
        ct.c_uint32,
        ct.c_uint32,
        ct.c_bool,
    )

    def observe(x, u, b, s, young, old, now, delay, update):
        if u.shape != ((19,) if dynamic_dt else (18,)):
            raise ValueError("unexpected observer input length")
        b, s = b.copy(), s.copy()
        fn(x, u, b, s, young, old, now, (now - delay) % 2**32, update)
        return b, s

    return observe, hashlib.sha256(text.encode()).hexdigest()


def generate(rng):
    x, _ = initial(rng)
    u = np.r_[
        excitation(rng),
        rng.uniform(0.002, 0.01),
        rng.uniform(0.1, 2),
        rng.integers(3, 64),
    ]
    u[8:11] = rng.normal(0, 0.12, 3) if rng.integers(2) else 0
    b = rng.normal(size=(6, 10))
    b[:, :4] /= np.linalg.norm(b[:, :4], axis=1)[:, None]
    return x, u, b, rng.normal(0, 0.1, 21)


def tau_gain(u):
    average = u[18] if len(u) == 19 else 0.01
    return average / max(
        average, np.clip(float(np.float32(0.01)) * u[17], float(np.float32(0.1)), 0.5)
    )


def freq(u):
    return np.clip(float(np.float32(u[16])), float(np.float32(0.1)), 30.0)


def fit(observe):
    rng = np.random.default_rng(4700)
    coeff = [[], [], []]
    pi_a = []
    pi_b = []
    for _ in range(256):
        x, u, b, s = generate(rng)
        # Disable the history correction to measure vertical integration alone.
        nb, ns = observe(x, u, b, s, 0, 1, 0, 25, False)
        f = freq(u)
        dt = u[7]
        e = b[0, 9] - s[2]
        dv = nb[0, 6] - b[0, 6]
        coeff[0].append((ns[0] - s[0]) / (e * f**3 * dt))
        coeff[1].append(((ns[1] - s[1] - dv) / dt - ns[0]) / (e * f**2))
        coeff[2].append(((ns[2] - s[2]) / dt - ns[1]) / (e * f))
        nb, ns = observe(x, u, b, s, 0, 1, 0, 25, True)
        err = x[3:9] - nb[1, 4:]
        g = tau_gain(u)
        pi_a.extend(np.column_stack((err * g, ns[6:12] * g * g)))
        pi_b.extend(nb[4, 4:] - b[4, 4:])
    return {
        "vertical": [float(np.median(v)) for v in coeff],
        "pi": np.linalg.lstsq(pi_a, pi_b, rcond=None)[0].tolist(),
    }


def predictor(fit_model):
    imu = json.loads((CHECKS / "046/model.json").read_text())
    ops = MixedCorrection()

    def predict(x, u, b, s, young, old, now, delay, update):
        b, s = b.copy(), s.copy()
        calibrated = u
        if len(u) == 19:
            calibrated = u.copy()
            calibrated[11:15] *= 0.01 / u[18]
        angle, dv = np.split(increments(imu["increment_models"], x, calibrated), 2)
        angle += s[3:6]
        mag = np.linalg.norm(angle)
        q = b[0, :4]
        if mag >= np.finfo(np.float32).eps:
            q = ops.multiply(
                q, np.r_[np.cos(ops.rate * mag), np.sin(ops.rate * mag) * angle / mag]
            )
        q = q / np.linalg.norm(q)
        b[0, :4] = q
        rotation = (qbasis(q) @ imu["matrix"]).reshape(3, 3).T
        delta = rotation @ dv
        delta[2] += imu["gravity"] * u[7]
        e = np.clip(b[0, 9] - s[2], -1e5, 1e5)
        f = freq(u)
        k = fit_model["vertical"]
        s[0] += e * k[0] * f**3 * u[7]
        s[1] += delta[2] + (s[0] + e * k[1] * f**2) * u[7]
        s[2] += (s[1] + e * k[2] * f) * u[7]
        b[0, 7:] += (b[0, 4:7] + imu["blend"] * delta) * u[7]
        b[0, 4:7] += delta
        s[15:18] = rotation @ np.cross(u[:3] / u[6], -u[8:11])
        s[18:21] = rotation @ (-u[8:11])
        if update:
            b[2 + young] = b[0]
            b[1] = b[2 + old]
            err = ops.multiply(b[1, :4] * [1, -1, -1, -1], x[24:])
            err /= np.linalg.norm(err)
            angular = err[1:] * (2 if err[0] >= 0 else -2)
            delay_sec = float(np.float32(0.001) * np.float32(delay))
            s[3:6] = angular * (0.5 / max(delay_sec, u[15])) * u[15]
            residual = x[3:9] - b[1, 4:]
            s[6:12] += residual
            s[12:15] = [
                np.linalg.norm(angular),
                np.linalg.norm(residual[:3]),
                np.linalg.norm(residual[3:]),
            ]
            g = tau_gain(u)
            p, i = fit_model["pi"]
            b[2:, 4:] += residual * (p * g) + s[6:12] * (i * g * g)
            b[0] = b[2 + young]
        return b, s

    return predict


def assess(observe, predict, seed, episodes, steps):
    rng = np.random.default_rng(seed)
    worst = np.zeros(4)
    failed = updates = wrap = 0
    first = None
    for ep in range(episodes):
        _, _, a, s = generate(rng)
        b, t = a.copy(), s.copy()
        now = int(rng.integers(2**32 - 128, 2**32))
        young = 0
        for j in range(steps):
            x, u, *_ = generate(rng)
            update = bool(rng.integers(3))
            updates += update
            young = (young + int(update)) % 4
            old = (young + 1) % 4
            now = (now + int(rng.integers(2, 12))) % 2**32
            delay = int(rng.integers(0, 150))
            wrap += now < delay
            a, s = observe(x, u, a, s, young, old, now, delay, update)
            b, t = predict(x, u, b, t, young, old, now, delay, update)
            errors = [
                np.max(np.abs(a[0] - b[0])),
                np.max(np.abs(a[1] - b[1])),
                np.max(np.abs(a[2:] - b[2:])),
                np.max(np.abs(s - t)),
            ]
            worst = np.maximum(worst, errors)
            if not np.all(np.array(errors) <= ATOL):
                failed += 1
                if first is None:
                    first = {
                        "episode": ep,
                        "step": j,
                        "errors": errors,
                        "aux_index": int(np.argmax(np.abs(s - t))),
                    }
    return {
        "seed": seed,
        "episodes": episodes,
        "steps": steps,
        "updates": updates,
        "wrapped_delay_calls": wrap,
        "failures": failed,
        "first_failure": first,
        "max_abs_current_delayed_history_aux": worst.tolist(),
    }


def coupled(source, inventory, out, observe, predict):
    propagate, _ = strapdown.oracle(source, inventory, out / "strapdown")
    cov, _ = strapdown.covariance.oracle(source, inventory, out / "covariance")
    fuse, _ = strapdown.fusion.oracle(source, inventory, out / "fusion", motion=True)
    imu_model = strapdown.predictor(json.loads((CHECKS / "046/model.json").read_text()))
    cov_model = strapdown.covariance.predictor(
        json.loads((CHECKS / "045/model.json").read_text())
    )
    rng = np.random.default_rng(4703)
    worst = np.zeros(4)
    first = None
    calls = failures = 0
    ba = bb = sa = sb = times = None
    young = now = 0

    def output(episode, step, xa, xb):
        nonlocal ba, bb, sa, sb, young, now, calls, failures, worst, first, times
        if step == 0:
            _, _, ba, sa = generate(rng)
            bb, sb = ba.copy(), sa.copy()
            young, now = 0, 2**32 - 32
            times = [(now - 10 * i) % 2**32 for i in [0, 3, 2, 1]]
        # One scheduled correction followed by high-rate inertial-only calls.
        for substep in range(int(rng.integers(1, 4))):
            _, u, *_ = generate(rng)
            ua, ub = u.copy(), u.copy()
            ua[11:15] = np.r_[xa[9:12], xa[15]]
            ub[11:15] = np.r_[xb[9:12], xb[15]]
            now = (now + round(1000 * u[7])) % 2**32
            update = substep == 0
            if update:
                young = (young + 1) % 4
                times[young] = now
            old = (young + 1) % 4
            args = young, old, now, (now - times[old]) % 2**32, update
            ba, sa = observe(xa, ua, ba, sa, *args)
            bb, sb = predict(xb, ub, bb, sb, *args)
            err = [
                np.max(np.abs(ba[0] - bb[0])),
                np.max(np.abs(ba[1] - bb[1])),
                np.max(np.abs(ba[2:] - bb[2:])),
                np.max(np.abs(sa - sb)),
            ]
            calls += 1
            worst = np.maximum(worst, err)
            if not np.all(np.array(err) <= ATOL):
                failures += 1
                if first is None:
                    first = {
                        "episode": episode,
                        "step": step,
                        "substep": substep,
                        "errors": err,
                    }

    core = strapdown.assess(
        propagate, imu_model, cov, cov_model, fuse, 4704, True, after_step=output
    )
    return {
        "filter": core,
        "observer_seed": 4703,
        "observer_calls": calls,
        "failed_observer_calls": failures,
        "first_failure": first,
        "max_abs_current_delayed_history_aux": worst.tolist(),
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
    predict = predictor(json.loads(path.read_text()))
    res = {
        "revision": SOURCE_REV,
        "wrapper_sha256": digest,
        "atol": ATOL,
        "independent": assess(observe, predict, 4701, 2048, 1),
        "rollout": assess(observe, predict, 4702, 32, 128),
        "coupled": coupled(args.source, args.inventory, args.out, observe, predict),
    }
    report = args.out / "results.json"
    if args.replay:
        if json.loads(report.read_text()) != res:
            raise RuntimeError("replay differs")
    else:
        report.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
