"""Observe and fit the native horizontal resets and their effect at entry to GPS aiding."""

import argparse
import ctypes as ct
import gzip
import json
from pathlib import Path

import gps_geometry
import numpy as np
from covariance_input import definition
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.expressions import evaluate

HERE = Path(__file__).parent
MOD = 2**32
PREDICATES = [
    "readyToUseGPS",
    "readyToUseRangeBeacon",
    "readyToUseExtNav",
    "optFlowDataPresent",
]


def oracle(source, inventory, out):
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as f:
        entries = {r["signature"]: r for r in map(json.loads, f)}
    names = [
        "ResetVelocity(void)",
        "ResetPosition(void)",
        "setAidingMode()",
        "checkGyroCalStatus(void)",
        "CorrectGPSForAntennaOffset(gps_elements &gps_data) const",
        "CorrectExtNavForSensorOffset(Vector3F &ext_position) const",
        *(s + "(void) const" for s in PREDICATES),
        *(
            s + "(Matrix24 &covMat, uint8_t first, uint8_t last)"
            for s in ("zeroRows", "zeroCols")
        ),
    ]
    members = [entries["NavEKF2_core::" + s] for s in names]
    base = source / "libraries"
    header = (base / "AP_NavEKF2/AP_NavEKF2_core.h").read_text()
    start = header.index("enum AidingMode {")
    (flow,) = [
        s
        for s in (base / "AP_NavEKF2/AP_NavEKF2.h").read_text().splitlines()
        if s.startswith("#define FLOW_USE_NAV ")
    ]
    (clamp,) = [
        e
        for e in entries.values()
        if e["path"].endswith("AP_Math.cpp")
        and e["signature"].startswith("constrain_value_line(")
    ]
    template = Path(__file__).with_suffix(".cpp.in").read_text()
    for tag, value in {
        "ENUM": header[start : header.index("};", start) + 2],
        "FLOW": flow,
        "ZERO": "\n".join(
            (base / "AP_NavEKF/AP_NavEKF_core_common.h").read_text().splitlines()[53:56]
        ),
        "CLAMP": "template <typename T>\n" + definition(source, clamp).decode(),
        "MEMBERS": "\n".join(definition(source, e).decode() for e in members),
    }.items():
        template = template.replace("@" + tag + "@", value)
    out.mkdir(parents=True, exist_ok=True)
    wrapper = out.resolve() / "reset.cpp"
    wrapper.write_text(template)
    bind = compile_library(
        source,
        out,
        ("AP_Math/vector3.cpp", "AP_Math/matrix3.cpp"),
        wrapper,
        extra_flags=(
            "-DAP_INTERNALERROR_ENABLED=0",
            "-DHAL_VISUALODOM_ENABLED=0",
            "-DAPM_BUILD_DIRECTORY=APM_BUILD_ArduCopter",
        ),
    )
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    f = bind("reset", None, arr, arr, arr, arr, arr, arr, ct.c_bool, ct.c_bool)

    def run(r, g, s, p, d, gate=None):
        s, p, d = s.copy(), p.copy(), d.copy()
        extended = gate is not None and gate.shape == (20,)
        if (r.shape, g.shape, s.shape, p.shape, d.shape) != (
            (30,),
            (28,),
            (7, 6),
            (24, 24),
            (27 if extended else 17,),
        ):
            raise ValueError("unexpected reset buffer shape")
        if gate is not None and not extended and (gate.shape != (13,) or r[1] != 1):
            raise ValueError("controller probe starts unaided")
        f(
            r,
            g,
            s,
            p,
            d,
            np.zeros(13) if gate is None else gate.astype(float),
            gate is not None,
            extended,
        )
        return s, p, d

    gy = bind("gyro_status", ct.c_bool, arr, arr, ct.c_double, ct.c_bool)

    def gyro(diag, rot, dt, compass):
        if np.shape(diag) != (3,) or np.shape(rot) != (3, 3):
            raise ValueError("expected three bias variances and a 3x3 rotation")
        return gy(
            np.ascontiguousarray(diag, dtype=float),
            np.ascontiguousarray(rot, dtype=float),
            dt,
            bool(compass),
        )

    return run, gyro, {e["signature"]: e["body_hash"] for e in members}


def sample(rng, i):
    r = rng.normal(size=30)
    now = int(rng.choice([rng.integers(1000, 200000), 2**24 + 15, MOD - 20, 40]))
    r[:2] = now, i % 3
    ages = rng.choice([0, 1, 249, 250, 251, 450], size=6)
    r[2:8] = (now - ages) % MOD
    r[8:12] = rng.uniform(0.05, 3, 4)
    r[[17, 21, 22, 26]] = rng.uniform(0.1, 3, 4)
    r[27] = rng.integers(3)
    g = gps_geometry.row(rng, i)
    s = rng.normal(size=(6, 6))
    s = np.vstack((s, s[0] - s[-1]))
    a = rng.normal(size=(24, 24))
    d = np.r_[
        rng.normal(size=4),
        8,
        rng.integers(2, size=3),
        rng.integers(100, size=6),
        r[1],
        i % 2,
        (i + 1) % 3,
    ]
    return r, g, s, a @ a.T, d


def fit(run):
    r, g, s, p, d = sample(np.random.default_rng(5601), 0)
    r[:8] = [10000, 0, 0, 0, 0, 0, 10001, 10000]
    g[8:14] = 0
    g[4:7] = [2, 3, 4]
    r[28:30] = 0
    # Observe whether a particular measurement replaces its distinct fallback.
    cutoffs = []
    for k in range(2, 6):
        lo, hi = 0, 1000
        while lo < hi:
            mid = (lo + hi) // 2
            r[2:6] = 0
            r[k] = r[0] - mid
            state, _, _ = run(r, g, s, p, d)
            fresh = (
                state[0, 0] == 2
                if k == 2
                else state[0, 2] == r[16]
                if k == 3
                else state[0, 3] == r[18]
                if k == 4
                else state[0, 3] == r[23]
            )
            if fresh:
                lo = mid + 1
            else:
                hi = mid
        cutoffs.append(lo)
    r[2:6] = 0
    _, cov, _ = run(r, g, s, p, d)
    r[2] = r[0]
    state, _, _ = run(r, g, s, p, d)
    return {
        "first_stale_ms": cutoffs,
        "unavailable_vel_variance": cov[3, 3],
        "time_gain": state[0, 3] / 2,
    }


def predicted(model, geometry, r, g, s, p, d, *, position_tree=None, per_ms=False):
    s, p, d = s.copy(), p.copy(), d.copy()
    v = s[0, :3]
    pos = s[0, 3:]
    prior = s[0].copy()
    f = (int(r[0]) - r[2:6].astype(np.int64)) % MOD < model["first_stale_ms"]
    reset = [3, 4, 6, 7]
    p[reset, :] = 0
    p[:, reset] = 0
    vn, pn = np.float32(r[8:10]).astype(float)
    if r[1]:
        v[:2] = 0
        pos[:2] = r[12:14]
        p[3, 3] = p[4, 4] = vn**2
        p[6, 6] = p[7, 7] = pn**2
    else:
        if f[0]:
            z = geometry(g, r[28:30])
            v[:2] = z[:2]
            elapsed = float(np.float32(r[6]) - np.float32(r[7]))
            if position_tree is None:
                pos[:2] = z[3:5] + model["time_gain"] * v[:2] * elapsed
            else:
                inputs = np.column_stack(
                    (z[3:5], v[:2], np.full(2, model["time_gain"] * elapsed))
                )
                if per_ms:
                    # Preserve native rounding when the uint32 clocks straddle rollover.
                    inputs[:, 1] = model["time_gain"] * v[:2]
                    inputs[:, 2] = elapsed
                pos[:2] = evaluate(position_tree, inputs, {})
            p[3, 3] = p[4, 4] = max(vn, r[10]) ** 2
            p[6, 6] = p[7, 7] = max(pn, r[11]) ** 2
            d[[4, 6, 9]] = [r[27], 0, r[0]]
        else:
            if f[1]:
                v[:] = r[14:17]
                p[3, 3] = p[4, 4] = p[5, 5] = r[17] ** 2
            else:
                v[:2] = 0
                p[3, 3] = p[4, 4] = model["unavailable_vel_variance"]
            if f[2]:
                pos[:2] = r[18:20]
                p[6, 6], p[7, 7] = r[21:23]
                d[[7, 10]] = [0, r[0]]
            elif f[3]:
                pos[:2] = r[23:25]
                p[6, 6] = p[7, 7] = r[26] ** 2
        d[[5, 8]] = [0, r[0]]
    s[1:, :2] = v[:2]
    s[1:, 3:5] = pos[:2]
    dims = [0, 1, 3, 4]
    d[:4] = s[0, dims] - prior[dims]
    d[11:13] = r[0]
    d[14] = r[1]
    return s, p, d


def fit_gyro(gyro):
    lo, hi = 0.0, 1.0
    for _ in range(90):
        mid = (lo + hi) / 2
        if gyro([mid, 0, 0], np.eye(3), 1, True):
            lo = mid
        else:
            hi = mid
    return lo


def learned_bias(model, diag, rot, dt, compass):
    bound = model["gyro_bound_at_one_second"] * dt**2
    if compass:
        return bool(np.all(diag <= bound))
    return bool(np.all(np.abs(rot[:2] @ diag) < bound))


def gyro_challenge(gyro, model):
    rng = np.random.default_rng(5605)
    wrong = passing = 0
    for i in range(4096):
        dt = rng.uniform(0.002, 0.06)
        rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        limit = dt**2 * model["gyro_bound_at_one_second"]
        diag = rng.uniform(0.01, 1.8, 3) * limit
        compass = i % 2 == 0
        value = gyro(diag, rot, dt, compass)
        wrong += value != learned_bias(model, diag, rot, dt, compass)
        passing += value
    for compass in [False, True]:
        for dt in [0.125, 0.25, 1]:
            b = model["gyro_bound_at_one_second"] * dt**2
            for d in [np.nextafter(b, 0), b, np.nextafter(b, np.inf)]:
                diag = np.array([d, 0, 0])
                wrong += gyro(diag, np.eye(3), dt, compass) != learned_bias(
                    model, diag, np.eye(3), dt, compass
                )
    return {
        "random_calls": 4096,
        "adjacent_threshold_calls": 18,
        "random_passes": passing,
        "wrong": wrong,
    }


def error(ref, got):
    return np.array([np.max(np.abs(a - b)) for a, b in zip(ref, got)])


def main(args):
    run, gyro, hashes = oracle(args.source, args.inventory, args.out)
    path = args.out / "model.json"
    if not args.replay:
        path.write_text(
            json.dumps(
                {**fit(run), "gyro_bound_at_one_second": fit_gyro(gyro)}, indent=2
            )
            + "\n"
        )
    model = json.loads(path.read_text())
    geometry = gps_geometry.predictor(
        json.loads((HERE / "checkpoints/053/model.json").read_text())
    )
    rng = np.random.default_rng(5602)
    worst = np.zeros(3)
    first = None
    failures = 0
    for i in range(4096):
        data = sample(rng, i)
        truth = run(*data)
        got = predicted(model, geometry, *data)
        err = error(truth, got)
        worst = np.maximum(worst, err)
        if not np.all(err <= 1e-9):
            failures += 1
            if first is None:
                first = {
                    "i": i,
                    "r": data[0].tolist(),
                    "native": truth[0][0].tolist(),
                    "got": got[0][0].tolist(),
                    "errors": err.tolist(),
                }
    gyro_stats = gyro_challenge(gyro, model)
    report = {
        "gyro": gyro_stats,
        "revision": SOURCE_REV,
        "members": hashes,
        "cases": 4096,
        "failures": failures,
        "worst": worst.tolist(),
        "first": first,
    }
    path = args.out / "results.json"
    print(json.dumps(report))
    if args.replay:
        if json.loads(path.read_text()) != report:
            raise ValueError("replay differs")
    else:
        path.write_text(json.dumps(report, indent=2) + "\n")
    if failures or gyro_stats["wrong"]:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    main(p.parse_args())
