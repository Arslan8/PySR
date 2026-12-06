"""Whole-definition oracle for the bounded height-only FuseVelPosNED domain."""

import argparse
import ctypes as ct
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from covariance_input import definition
from height_fusion_input import ATOL, predict, sample
from height_gate_attitude import CHECKS
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.bilinear import BilinearMap


def build_member(source, inventory, out, extension=""):
    if json.loads((inventory / "inventory.json").read_text())["commit"] != SOURCE_REV:
        raise ValueError("unexpected inventory revision")
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as stream:
        rows = list(map(json.loads, stream))
    core = [
        "FuseVelPosNED()",
        "ResetHeight(void)",
        "ForceSymmetry()",
        "ConstrainVariances()",
        "zeroRows(Matrix24 &covMat, uint8_t first, uint8_t last)",
        "zeroCols(Matrix24 &covMat, uint8_t first, uint8_t last)",
    ]
    math = [
        "QuaternionT<T>::rotate(const Vector3<T> &v)",
        "QuaternionT<T>::from_axis_angle(Vector3<T> v)",
        "QuaternionT<T>::from_axis_angle(const Vector3<T> &axis, T theta)",
        "&QuaternionT<T>::operator*=(const QuaternionT<T> &v)",
    ]

    def body(sig):
        (row,) = [r for r in rows if r["signature"] == sig]
        return definition(source, row).decode()

    (clamp,) = [
        r
        for r in rows
        if r["path"] == "libraries/AP_Math/AP_Math.cpp"
        and r["signature"].startswith("constrain_value_line(")
    ]
    root = source / "libraries"
    header = (root / "AP_NavEKF2/AP_NavEKF2_core.h").read_text().splitlines()
    common = (root / "AP_NavEKF/AP_NavEKF_core_common.h").read_text().splitlines()
    text = Path(__file__).with_suffix(".cpp.in").read_text()
    for key, value in {
        "LIMIT": "\n".join(header[65:70]),
        "STATE_LAYOUT": "\n".join(header[401:413]),
        "ZERO_RANGE": "\n".join(common[53:56]),
        "MEMBERS": "\n".join(body("NavEKF2_core::" + sig) for sig in core),
        "MATH": "\n".join(
            "template <typename T>\n" + s
            for s in [definition(source, clamp).decode(), *(body(sig) for sig in math)]
        ),
    }.items():
        text = text.replace("@" + key + "@", value)
    out.mkdir(parents=True, exist_ok=True)
    wrapper = out / "member.cpp"
    text += extension
    wrapper.write_text(text)
    bind = compile_library(
        source,
        out,
        "AP_Math/vector3.cpp",
        wrapper.resolve(),
        extra_flags=(
            "-DAP_INTERNALERROR_ENABLED=0",
            "-DAPM_BUILD_DIRECTORY=APM_BUILD_ArduCopter",
        ),
    )
    return bind, hashlib.sha256(text.encode()).hexdigest()


def oracle(source, inventory, out):
    bind, digest = build_member(source, inventory, out)
    ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    call = bind("step", None, ptr, ptr, ptr, ct.c_uint, ct.c_uint32, ptr)

    def observe(state, obs, mode, now):
        x, p, d = (v.copy() for v in state)
        call(x, p, obs, mode, now, d)
        return x, p, d

    return observe, digest


def predictor():
    model = json.loads((CHECKS / "040/model.json").read_text())
    params = json.loads((CHECKS / "042/parameters.json").read_text())
    (prod,) = [
        r
        for r in json.loads((CHECKS / "007/results.json").read_text())["results"]
        if r["function"] == "quaternion_product"
    ]
    multiply = BilinearMap.unpack(prod["model"])

    def transition(state, obs, mode, now):
        x, p, d = (v.copy() for v in state)
        z, r, pct, ext, ext_noise, gps = obs
        ground, timeout, bad = (bool(mode & k) for k in (1, 2, 4))
        width = max(params["floor"], params["scale"] * pct)
        d[20] = x[8] - z
        d[21] = p[8, 8] + r
        d[18] = d[20] ** 2 / (width**2 * d[21])
        d[19] = timeout
        if d[18] >= 1 and not (bad or timeout):
            return x, p, d
        elapsed_ms = (now - int(d[0])) % 2**32
        dt = float(np.float32(elapsed_ms) * np.float32(0.001))
        d[2] = d[2] + (d[20] - d[2]) * dt / (dt + 2) if ground else 0
        d[0] = now
        if timeout:
            d[1] = now
            d[4] = z - x[8]
            x[8] = z
            d[3] = z + 0.2 if ground else max(z + 0.2, d[3])
            if ground:
                x[5] = 0
            elif mode & 32:
                x[5] = gps
            elif mode & 64:
                x[5] = ext
            d[6:9] = z
            d[9:12] = x[5]
            d[12:15] = z
            d[15:18] = x[5]
            p[[5, 8], :] = 0
            p[:, [5, 8]] = 0
            p[8, 8] = r
            p[5, 5] = ext_noise**2 if mode & 64 else 0.25
            d[19] = 0
        d[20] = x[8] - z
        d[21] = p[8, 8] + r
        post, p, _, healthy = predict(model, x[:24], p, z, r, (mode >> 3) & 3)
        x[:24] = post
        d[5] = not healthy
        norm = np.linalg.norm(x[:3])
        if healthy and norm >= np.finfo(np.float32).eps:
            angle = params["angle_rate"] * norm
            x[24:] = multiply(
                x[24:], np.r_[np.cos(angle), np.sin(angle) * x[:3] / norm]
            )
        return x, p, d

    return transition


def evaluate(observe, transition, seed, episodes, steps):
    rng = np.random.default_rng(seed)
    worst = np.zeros(5)
    first = None
    counts = {
        "timeouts": 0,
        "gate_veto": 0,
        "covariance_veto": 0,
        "applied": 0,
        "failures": 0,
    }
    exact = [0, 1, 5, 19]
    for episode in range(episodes):
        state, p, *_ = sample(rng, "nominal")
        q = rng.normal(size=4)
        d = rng.normal(size=22)
        now = int(rng.integers(2**32 - 150, 2**32))
        d[0:2] = [now, (now - 500) % 2**32]
        d[5] = episode % 2
        a = b = (np.r_[state, q / np.linalg.norm(q)], p, d)
        for step in range(steps):
            obs = np.array(
                [
                    rng.uniform(-20, 20),
                    rng.uniform(0.05, 5),
                    rng.integers(50, 650),
                    rng.normal(),
                    rng.uniform(0.1, 2),
                    rng.normal(),
                ]
            )
            mode = int(rng.integers(128))
            now = (now + int(rng.integers(1, 200))) % 2**32
            a = observe(a, obs, mode, now)
            b = transition(b, obs, mode, now)
            err = [
                np.max(np.abs(a[0][:24] - b[0][:24])),
                np.max(np.abs(a[0][24:] - b[0][24:])),
                np.max(np.abs(a[1] - b[1])),
                np.max(np.abs(a[2] - b[2])),
                np.max(np.abs(a[2][exact] - b[2][exact])),
            ]
            worst = np.maximum(worst, err)
            counts["timeouts"] += bool(mode & 2)
            counts[
                "gate_veto"
                if a[2][0] != now
                else ("covariance_veto" if a[2][5] else "applied")
            ] += 1
            if not (np.all(np.array(err) <= ATOL) and err[-1] == 0):
                counts["failures"] += 1
                if first is None:
                    first = {
                        "episode": episode,
                        "step": step,
                        "mode": mode,
                        "errors": err,
                    }
    return {
        "seed": seed,
        "episodes": episodes,
        "steps": steps,
        **counts,
        "worst_state_quat_cov_diagnostics_exact": worst.tolist(),
        "first_failure": first,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["source", "inventory", "out"]:
        p.add_argument(key, type=Path)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    observe, digest = oracle(args.source, args.inventory, args.out)
    transition = predictor()
    result = {
        "revision": SOURCE_REV,
        "wrapper_sha256": digest,
        "atol": ATOL,
        "one_step": evaluate(observe, transition, 4302, 2048, 1),
        "rollout": evaluate(observe, transition, 4303, 32, 128),
    }
    path = args.out / "results.json"
    if args.replay:
        if json.loads(path.read_text()) != result:
            raise RuntimeError("replay differs")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
