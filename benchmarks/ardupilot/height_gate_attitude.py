"""Compose native height gating, covariance/state correction and quaternion rotation."""

import argparse
import ctypes as ct
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from covariance_input import definition
from height_fusion_input import ATOL, native_probe, predict, sample
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.bilinear import BilinearMap

CHECKS = Path(__file__).parent / "checkpoints"


def boundaries(source, inventory, out):
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as stream:
        rows = list(map(json.loads, stream))

    def lookup(path, signature):
        (row,) = [
            r for r in rows if r["path"].endswith(path) and r["signature"] == signature
        ]
        return definition(source, row).decode(), row["line"]

    body, start = lookup(
        "/AP_NavEKF2_PosVelFusion.cpp", "NavEKF2_core::FuseVelPosNED()"
    )
    gate = "\n".join(body.splitlines()[744 - start : 756 - start])
    parts = ["#include <AP_Math/AP_Math.h>"]
    for sig in [
        "QuaternionT<T>::rotate(const Vector3<T> &v)",
        "QuaternionT<T>::from_axis_angle(Vector3<T> v)",
        "QuaternionT<T>::from_axis_angle(const Vector3<T> &axis, T theta)",
        "&QuaternionT<T>::operator*=(const QuaternionT<T> &v)",
    ]:
        code, _ = lookup("/quaternion.cpp", sig)
        parts.extend(["template <typename T>", code])
    parts.extend(
        [
            """extern "C" bool gate(double height, double z, double prior,
          double variance, int16_t pct, bool badIMUdata, double *ratio) {
        enum { AID_NONE, PV_AidingMode }; constexpr bool onGround=false;
        struct {int16_t _hgtInnovGate;} config{pct}; auto frontend=&config;
        struct {Vector3F position;} stateStruct;
        stateStruct.position.z=height;
        ftype velPosObs[6]{}, innovVelPos[6]{}, varInnovVelPos[6]{};
        ftype P[24][24]{}, R_OBS_DATA_CHECKS[6]{}, hgtTestRatio;
        bool hgtHealth; P[8][8]=prior; velPosObs[5]=z; R_OBS_DATA_CHECKS[5]=variance;
        """,
            gate,
            """*ratio=hgtTestRatio; return hgtHealth;
    }
    extern "C" void rotate(double *q, const double *delta) {
        QuaternionF value(q);
        value.rotate(Vector3F(delta[0],delta[1],delta[2]));
        q[0]=value.q1; q[1]=value.q2; q[2]=value.q3; q[3]=value.q4;
    }""",
        ]
    )
    out.mkdir(parents=True, exist_ok=True)
    wrapper = out / "boundaries.cpp"
    wrapper.write_text("\n".join(parts))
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
    ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    gate_fn = bind("gate", ct.c_bool, *([ct.c_double] * 4), ct.c_int16, ct.c_bool, ptr)
    rotate_fn = bind("rotate", None, ptr, ptr)

    def measure(h, z, p, r, g, bad):
        ratio = np.empty(1)
        ok = gate_fn(h, z, p, r, g, bad, ratio)
        return ok, float(ratio[0])

    def rotate(q, delta):
        q = q.copy()
        rotate_fn(q, np.ascontiguousarray(delta))
        return q

    return measure, rotate, hashlib.sha256(wrapper.read_bytes()).hexdigest()


def run(source, inventory, out, replay):
    native, inner_hash = native_probe(source, inventory, out / "inner")
    gate, rotate, outer_hash = boundaries(source, inventory, out / "outer")
    model = json.loads((CHECKS / "040/model.json").read_text())
    (product,) = [
        r
        for r in json.loads((CHECKS / "007/results.json").read_text())["results"]
        if r["function"] == "quaternion_product"
    ]
    multiply = BilinearMap.unpack(product["model"])
    params_file = out / "parameters.json"
    if not replay:
        # Infer gate scale and floor from two unit-innovation, unit-variance calls.
        floor = 1 / np.sqrt(gate(1, 0, 0.5, 0.5, 0, False)[1])
        scale = 1 / np.sqrt(gate(1, 0, 0.5, 0.5, 512, False)[1]) / 512
        rotation = rotate(np.array([1.0, 0, 0, 0]), np.array([0.5, 0, 0]))
        rate = float(np.arctan2(rotation[1], rotation[0]) / 0.5)
        params_file.write_text(
            json.dumps({"floor": floor, "scale": scale, "angle_rate": rate}, indent=2)
            + "\n"
        )
    params = json.loads(params_file.read_text())

    def observed(state, z, r, flags, pct, bad):
        x, p, q = state
        ok, ratio = gate(x[8], z, p[8, 8], r, pct, bad)
        if not ok:
            return state, 0, ratio
        x, p, _, healthy = native(x, p, z, r, flags)
        return (x, p, rotate(q, x[:3]) if healthy else q), 2 if healthy else 1, ratio

    def inferred(state, z, r, flags, pct, bad):
        x, p, q = state
        width = max(params["floor"], params["scale"] * pct)
        ratio = (x[8] - z) ** 2 / (width**2 * (p[8, 8] + r))
        if ratio >= 1 and not bad:
            return state, 0, ratio
        x, p, _, healthy = predict(model, x, p, z, r, flags)
        if healthy:
            norm = np.linalg.norm(x[:3])
            if norm >= np.finfo(np.float32).eps:
                angle = params["angle_rate"] * norm
                q = multiply(q, np.r_[np.cos(angle), np.sin(angle) * x[:3] / norm])
        return (x, p, q), 2 if healthy else 1, ratio

    def assess(seed, n, steps, edges=False, bounded=False):
        rng = np.random.default_rng(seed)
        decisions = [0, 0, 0]
        fail = 0
        worst = np.zeros(4)
        first = None
        for ep in range(n):
            x, p, *_ = sample(rng, "nominal")
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            if bounded:
                # Preserve prior correlations, and keep diagonals below cleanup caps.
                # Vary active flags in the stress rollout; here keep all gains enabled.
                scales = np.minimum(
                    1.0, np.sqrt(np.array(model["caps"]) * 0.2 / p.diagonal())
                )
                p *= np.outer(scales, scales)
            if edges:
                x[8] = 0
                p[8, :] = 0
                p[:, 8] = 0
                p[8, 8] = 0.5
            a = b = (x, p, q)
            for step in range(steps):
                pct = int(rng.choice([50, 100, 225, 500, 1000]))
                r = rng.uniform(0.05, 5)
                z = rng.uniform(-16, 16)
                bad = bool(rng.integers(5) == 0)
                if edges:
                    r = 0.5
                    width = max(params["floor"], params["scale"] * pct)
                    z = [np.nextafter(width, 0), width, np.nextafter(width, np.inf)][
                        ep % 3
                    ]
                    bad = False
                obs = z, r, int(rng.integers(4)), pct, bad
                if bounded:
                    obs = z, r, 0, pct, bad
                a, d, ratio = observed(a, *obs)
                b, e, v = inferred(b, *obs)
                err = [float(np.max(np.abs(u - w))) for u, w in zip(a, b)] + [
                    abs(ratio - v)
                ]
                worst = np.maximum(worst, err)
                decisions[d] += 1
                if d != e or not np.all(np.asarray(err) <= ATOL):
                    fail += 1
                    if first is None:
                        first = {
                            "episode": ep,
                            "step": step,
                            "native": d,
                            "predicted": e,
                            "errors": err,
                        }
        return {
            "seed": seed,
            "episodes": n,
            "steps": steps,
            "decision_counts": decisions,
            "failed": fail,
            "first_failure": first,
            "max_abs_state_cov_quat_ratio": worst.tolist(),
        }

    report = {
        "revision": SOURCE_REV,
        "inner_sha256": inner_hash,
        "outer_sha256": outer_hash,
        "atol": ATOL,
        "one_step": assess(4200, 1024, 1),
        "rollout": assess(4201, 32, 128),
        "bounded_rollout": assess(4203, 32, 128, bounded=True),
        "gate_edges": assess(4202, 192, 1, True),
    }
    result = out / "results.json"
    if replay:
        if json.loads(result.read_text()) != report:
            raise RuntimeError("replay differs")
    else:
        result.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["source", "inventory", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    run(args.source, args.inventory, args.out, args.replay)
