"""Recover a tilt-compensated compass reset from observations of pinned native EKF2."""

import argparse
import ctypes as ct
import gzip
import json
from pathlib import Path

import numpy as np
from covariance_input import definition
from native import compile_library

from pysr.recursive.bilinear import BilinearMap

HERE = Path(__file__).parent


def oracle(source, inventory, out):
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as f:
        rows = {r["signature"]: r for r in map(json.loads, f)}
    names = [
        "controlMagYawReset()",
        "calcQuatAndFieldStates(ftype roll, ftype pitch)",
        "StoreQuatRotate(const QuaternionF &deltaQuat)",
        "recordYawReset()",
        "recordMagReset()",
        "zeroAttCovOnly()",
        "alignMagStateDeclination()",
        "MagDeclination(void) const",
        *(
            s + "(Matrix24 &covMat, uint8_t first, uint8_t last)"
            for s in ("zeroRows", "zeroCols")
        ),
    ]
    entries = [rows["NavEKF2_core::" + n] for n in names]
    root = source / "libraries"
    header = (root / "AP_NavEKF2/AP_NavEKF2_core.h").read_text().splitlines()
    text = Path(__file__).with_suffix(".cpp.in").read_text()
    for tag, val in {
        "CONSTANTS": "\n".join(
            l
            for l in header
            if l.startswith(
                ("#define EKF2_MAG_FINAL_RESET_ALT ", "#define MAG_ANOMALY_RESET_MAX ")
            )
        ),
        "ZERO": "\n".join(
            (root / "AP_NavEKF/AP_NavEKF_core_common.h").read_text().splitlines()[53:56]
        ),
        "MEMBERS": "\n".join(definition(source, e).decode() for e in entries),
    }.items():
        text = text.replace("@" + tag + "@", val)
    out.mkdir(parents=True, exist_ok=True)
    wrapper = out.resolve() / "magnetic.cpp"
    wrapper.write_text(text)
    units = tuple(
        "AP_Math/" + n + ".cpp"
        for n in ("AP_Math", "vector2", "vector3", "matrix3", "quaternion")
    )
    bind = compile_library(
        source,
        out,
        units,
        wrapper,
        extra_flags=(
            "-DAP_INTERNALERROR_ENABLED=0",
            "-DAPM_BUILD_DIRECTORY=APM_BUILD_ArduCopter",
        ),
    )
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fn = bind("magnetic", None, arr, arr, arr, arr)

    def run(r, q, p, d):
        if (r.shape, q.shape, p.shape, d.shape) != ((18,), (7, 4), (24, 24), (23,)):
            raise ValueError("wrong magnetic reset buffer dimensions")
        q, p, d = q.copy(), p.copy(), d.copy()
        fn(r, q, p, d)
        return q, p, d

    return run, {e["signature"]: e["body_hash"] for e in entries}


def sample(rng, i):
    r = rng.normal(size=18)
    r[3:5] = rng.uniform(-0.5, 0.5, 2)
    r[[5, 6, 10, 15, 16]] = [i % 2, (i // 2) % 2, (i // 4) % 2, (i // 8) % 2, 1]
    r[11] = rng.uniform(0.02, 0.5)
    r[14] = rng.integers(2**32)
    # Exercise initial ground and airborne resets, below the final altitude threshold.
    r[17] = r[12]
    q = rng.normal(size=(7, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    a = rng.normal(size=(24, 24))
    p = a @ a.T
    d = rng.normal(size=23)
    d[4] = r[14] if i % 3 else (r[14] - 1) % 2**32
    d[5:12] = [i % 5 == 0, 0, 0, 0, i % 7 != 0, 1, i % 3 == 0]
    d[12] = r[12]
    d[14:18] = q[0]
    d[18:22] = q[i % 2]
    d[22] = 0
    return r, q, p, d


def angles(q):
    w, x, y, z = q
    # Native safe_asin casts its argument to float and calls the scalar libm asinf.
    pitch = _asinf(np.clip(np.float32(2 * (w * y - z * x)), -1, 1))
    return np.array(
        [
            np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            pitch,
            np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        ]
    )


_asinf = ct.CDLL(None).asinf
_asinf.argtypes = [ct.c_float]
_asinf.restype = ct.c_float


def quat(roll, pitch, yaw):
    cr, cp, cy = np.cos(np.array([roll, pitch, yaw]) / 2)
    sr, sp, sy = np.sin(np.array([roll, pitch, yaw]) / 2)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )


def multiply(a, b):
    return np.r_[
        a[0] * b[0] - a[1:] @ b[1:],
        a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:]),
    ]


def rotate(q, v):
    return v + 2 * np.cross(q[1:], np.cross(q[1:], v) + q[0] * v)


def field_inputs(r, q):
    roll, pitch, _ = angles(q)
    v = rotate(quat(roll, pitch, 0), r[:3])
    decl = r[4] if r[5] and r[6] > 0 else float(np.float32(r[3]))
    return np.r_[v, decl]


def wrap(x):
    angle = x % (2 * np.pi)
    return angle - 2 * np.pi if angle > np.pi else angle


def learned_product():
    library = json.loads((HERE / "checkpoints/007/results.json").read_text())["results"]
    (entry,) = [a for a in library if a["function"] == "quaternion_product"]
    return BilinearMap.unpack(entry["model"])


def apply_rotation(product, order, before, after, history):
    conjugate = before * np.array([1, -1, -1, -1])
    delta = product(after, conjugate) if order[0] else product(conjugate, after)
    return np.array(
        [product(delta, h) if order[1] else product(h, delta) for h in history]
    )


def fit_history(run):
    rng = np.random.default_rng(5801)
    product = learned_product()
    orders = [[i, j] for i in (0, 1) for j in (0, 1)]
    residual = np.zeros(len(orders))
    for i in range(64):
        r, q, p, d = sample(rng, i)
        d[9] = 1
        target = run(r, q, p, d)[0]
        for j, order in enumerate(orders):
            got = apply_rotation(product, order, q[0], target[0], q[1:])
            residual[j] = max(residual[j], np.max(abs(got - target[1:])))
    return {
        "orders": orders,
        "max_errors": residual.tolist(),
        "selected": orders[int(np.argmin(residual))],
    }


def predict(r, q, p, d, heading, product, order):
    q, p, d = q.copy(), p.copy(), d.copy()
    old = q[0].copy()
    # Sampled initial alignment domain excludes an altitude-driven anomaly reset.
    dot = abs(old @ d[18:22])
    stable = 2 * np.arccos(np.clip(dot, 0, 1)) < float(np.float32(0.1745))
    if not d[7]:
        d[18:22] = old
    if not r[15]:
        d[22] = 0
    d[10] = 0
    reset = bool(d[9] or (stable and not d[5] and not d[7]))
    if not (reset or d[11]):
        return q, p, d
    if not r[16]:
        raise ValueError("heading requires an available compass")
    roll, pitch, old_yaw = angles(old)
    x = field_inputs(r, old)
    yaw = heading(x)
    new = quat(roll, pitch, yaw)
    d[3] = (d[3] if r[14] == d[4] else 0) + wrap(yaw - old_yaw)
    d[4] = r[14]
    var = np.diag(p)[:3].copy()
    p[:3, :] = 0
    p[:, :3] = 0
    p[np.arange(3), np.arange(3)] = var
    if not r[10]:
        field = r[7:10] if r[5] and r[6] > 0 else rotate(new, r[:3])
        length = np.linalg.norm(field[:2])
        d[:3] = [length * np.cos(x[3]), length * np.sin(x[3]), field[2]]
        p[18:22, :] = 0
        p[:, 18:22] = 0
        idx = np.arange(18, 22)
        p[idx, idx] = float(np.float32(r[11])) ** 2
    d[6] = 1
    d[8] = bool(d[8] or r[15])
    d[11] = 0
    d[12:14] = r[12:14]
    d[14:18] = old
    if reset:
        q[0] = new
        q[1:] = apply_rotation(product, order, old, new, q[1:])
        d[5] = 1
        d[7] = bool(d[7] or r[15])
        d[9] = 0
    return q, p, d


class NavigationHeading:
    def __init__(self, source, inventory, out, *, calibrate=False):
        from pysr.recursive.expressions import Node, evaluate

        self.native, self.hashes = oracle(source, inventory, out)
        result = json.loads((HERE / "checkpoints/058/search.json").read_text())
        tree = Node.unpack(result["reports"][-1]["tree"])
        self.heading = lambda a: evaluate(tree, a[None, :], {})[0]
        self.product = learned_product()
        if calibrate:
            self.history_model = fit_history(self.native)
        else:
            self.history_model = json.loads(
                (HERE / "checkpoints/058/history.json").read_text()
            )
        self.events = []

    def fitted(self, r, q, p, d):
        return predict(
            r, q, p, d, self.heading, self.product, self.history_model["selected"]
        )

    def start(self, x, ep):
        rng = np.random.default_rng(5850 + ep)
        self.measurement = rng.normal(0, 0.35, 3)
        self.dec = rng.uniform(-0.4, 0.4)
        d = np.zeros(23)
        d[:3] = x[16:19]
        d[14:18] = d[18:22] = x[24:]
        self.memory = [d.copy(), d.copy()]
        self.event = {}

    def step(self, k, j, ep, alignment, x, buf, p, now, *, packet=None):
        if alignment[6] or not alignment[7] or (packet is None and j % 7 != ep % 7):
            return p
        r = np.zeros(18)
        measurement = self.measurement if packet is None else packet[10:13]
        r[:5] = [*measurement, self.dec, -self.dec]
        r[5:10] = [ep % 2, 1, 0.3, 0.1, 0.4]
        r[11:18] = [0.05, x[8], 0, now, 1, 1, x[8]]
        d = self.memory[k]
        d[9:11] = alignment[7:9]
        d[12] = x[8]
        q = np.vstack((x[24:], buf[:, :4]))
        result = self.native(r, q, p, d) if k == 0 else self.fitted(r, q, p, d)
        q, p, d = result
        self.memory[k] = d
        x[24:] = q[0]
        buf[:, :4] = q[1:]
        x[16:19] = d[:3]
        alignment[[6, 7, 8]] = d[[5, 9, 10]]
        self.event["native" if k == 0 else "fitted"] = {
            "frame": j,
            "delta_yaw": d[3],
            "quaternion": q[0].tolist(),
        }
        if packet is not None:
            event = self.event["native" if k == 0 else "fitted"]
            event["measurement_ms"] = int(packet[13])
            event["field"] = measurement.tolist()
        if k == 1:
            self.events.append(self.event)
        return p


def assess(run, fitted):
    rng = np.random.default_rng(5802)
    worst = np.zeros(3)
    bad = wrong = 0
    first = None
    resets = 0
    for i in range(4096):
        data = sample(rng, i)
        a = run(*data)
        b = fitted(*data)
        err = np.array([np.max(np.abs(l - r)) for l, r in zip(a, b)])
        worst = np.maximum(worst, err)
        if not np.all(err <= 1e-9):
            bad += 1
            if first is None:
                first = {"case": i, "errors": err.tolist()}
        resets += int(np.max(abs(a[0][0] - data[1][0])) > 1e-9)
        wrong += int(np.max(abs(a[0][1:] - data[1][1:])) > 1e-9)
    return {
        "seed": 5802,
        "cases": 4096,
        "failures": bad,
        "first": first,
        "max_errors": worst.tolist(),
        "changed_attitudes": resets,
        "omit_history_rotation_errors": wrong,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    heading = NavigationHeading(args.source, args.inventory, args.out, calibrate=True)
    report = {"members": heading.hashes, **assess(heading.native, heading.fitted)}
    history = args.out / "history.json"
    if args.replay:
        if json.loads(history.read_text()) != heading.history_model:
            raise ValueError("history calibration differs")
    else:
        history.write_text(json.dumps(heading.history_model, indent=2) + "\n")
    dest = args.out / "results.json"
    if args.replay:
        if json.loads(dest.read_text()) != report:
            raise ValueError("replay differs")
    else:
        dest.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    if report["failures"]:
        raise SystemExit(1)
