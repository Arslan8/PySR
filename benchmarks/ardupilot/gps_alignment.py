"""Measure GPS qualification, origin acquisition and multi-lane origin adoption."""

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

from pysr.recursive.harmonic import HarmonicModel

HERE = Path(__file__).parent
MOD = 2**32
F = np.float32
ATOL = 1e-9
SIGNATURES = [
    "NavEKF2_core::calcGpsGoodToAlign(void)",
    "NavEKF2_core::setOrigin(const Location &loc)",
    "NavEKF2_core::setOriginLLH(const Location &loc)",
    "NavEKF2::setOriginLLH(const Location &loc)",
]


def oracle(source, inventory, out, *, cold=False):
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as stream:
        entries = list(map(json.loads, stream))

    def entry(name):
        (r,) = [r for r in entries if r["signature"] == name]
        return r

    def body(name):
        return definition(source, entry(name)).decode()

    reader = entry("NavEKF2_core::readGpsData()")
    origin_block = (
        definition(source, reader)
        .decode()
        .splitlines()[585 - reader["line"] : 624 - reader["line"]]
    )
    constants = (
        (source / "libraries/AP_NavEKF2/AP_NavEKF2_core.h")
        .read_text()
        .splitlines()[36:44]
    )
    (rate,) = [
        l
        for l in (source / "libraries/AP_NavEKF2/AP_NavEKF2_core.cpp")
        .read_text()
        .splitlines()
        if l.startswith("#define earthRate ")
    ]
    (clamp,) = [
        r
        for r in entries
        if r["path"].endswith("/AP_Math.cpp")
        and r["signature"].startswith("constrain_value_line(")
    ]
    location = gps_geometry.location_definitions(body) + [
        body("Location::get_distance(const Location &loc2) const")
    ]
    members = [
        body(s)
        for s in SIGNATURES
        + ["NavEKF2_core::calcEarthRateNED(Vector3F &omega, int32_t latitude) const"]
    ]
    for sig in (
        "NavEKF2_core::readGpsData()",
        "NavEKF2_core::calcGpsGoodForFlight(void)",
        "NavEKF2_core::alignMagStateDeclination()",
    ):
        members.append(body(sig))
    text = Path(__file__).with_suffix(".cpp.in").read_text()
    for tag, value in {
        "LOCATION": "\n".join(location),
        "ACQUIRE": "\n".join(origin_block).replace(
            "alignMagStateDeclination();",
            "++magAlignCalls; alignMagStateDeclination();",
        ),
        "CONSTANTS": "\n".join([*constants, rate]),
        "CLAMP": definition(source, clamp).decode(),
        "MEMBERS": "\n".join(members),
    }.items():
        text = text.replace("@" + tag + "@", value)
    out.mkdir(parents=True, exist_ok=True)
    wrapper = out / "alignment.cpp"
    wrapper.write_text(text)
    bind = compile_library(
        source,
        out,
        ("AP_Math/vector2.cpp", "AP_NavEKF/EKF_Buffer.cpp"),
        wrapper.resolve(),
        extra_flags=(
            "-DAP_INTERNALERROR_ENABLED=0",
            "-DAPM_BUILD_DIRECTORY=APM_BUILD_ArduCopter",
        ),
    )
    arr = np.ctypeslib.ndpointer(np.float64, ndim=2, flags="C_CONTIGUOUS")
    if cold:
        fn = bind(
            "cold_sequence",
            ct.c_bool,
            arr,
            ct.c_uint,
            ct.c_uint32,
            arr,
            ct.c_bool,
            ct.c_bool,
            ct.c_bool,
        )

        def read(rows, start, *, reset=True, latest=False, unaided=False):
            rows = np.ascontiguousarray(rows, dtype=float)
            if rows.ndim != 2 or rows.shape[1] != 39:
                raise ValueError("expected 39 cold receiver fields")
            output = np.empty((len(rows), 43 if latest else 38))
            if not fn(rows, len(rows), start, output, reset, latest, unaided):
                raise MemoryError("GPS ring allocation")
            return output

        return (
            read,
            entry("NavEKF2_core::calcGpsGoodForFlight(void)")["body_hash"],
            reader["body_hash"],
        )
    call = bind("sequence", None, arr, ct.c_uint, arr)

    def run(rows):
        rows = np.ascontiguousarray(rows, dtype=float)
        if (
            rows.ndim != 2
            or rows.shape[1] != 34
            or not np.isin(rows[:, 0], [0, 1]).all()
        ):
            raise ValueError("expected 34 fields and lane 0 or 1")
        result = np.empty((len(rows), 35))
        call(rows, len(rows), result)
        return result

    return run, {s: entry(s)["body_hash"] for s in SIGNATURES}


def clean(n=1):
    r = np.zeros((n, 34))
    r[:, 2] = r[:, 3] = 1000 + np.arange(n) * 1000
    r[:, 7] = 8
    r[:, 8] = 100
    r[:, 9] = r[:, 11] = r[:, 14] = 1
    r[:, 18] = 255
    r[:, 19] = 100
    r[:, 20] = 1 + 8 + 32
    r[:, 33] = 1
    return r


def fit(run):
    def transition(good, delay):
        r = clean(3 if good else 2)
        if good:
            r[1, 2:4] = 12000
            r[-1, 7] = 1
        r[-1, 2:4] = r[-2, 2] + delay
        return bool(run(r)[-1, 1]) != good

    timers = []
    for good in (False, True):
        lo, hi = 0, 20000
        while lo < hi:
            mid = (lo + hi) // 2
            if transition(good, mid):
                hi = mid
            else:
                lo = mid + 1
        timers.append(lo)
    # Isolate each reported failure and query one enabled configuration bit at a time.
    faults = [
        (4, 20000),
        (15, 20),
        (16, 20),
        (10, 20),
        (12, 20),
        (13, 20),
        (8, 800),
        (7, 1),
        (21, 2),
    ]
    masks = []
    for j, (column, value) in enumerate(faults):
        flags = []
        for k in range(8):
            r = clean()
            r[0, column] = value
            r[0, 18] = 1 << k
            if run(r)[0, 2 + j]:
                flags.append(1 << k)
        (bit,) = flags
        masks.append(bit)
    r = clean(2)
    r[:, 15] = [1, 0]
    r[:, 16] = [1, 0]
    v = run(r)
    accept = []
    for absolute in (0, 1):
        for ext in (0, 1):
            r = clean()
            r[0, [1, 31, 32]] = [2, absolute, ext]
            accept.append(bool(run(r)[0, 0]))
    frontend = []
    for mode in range(4):
        for present in (0, 1):
            r = clean()
            r[0, [1, 30, 33]] = [1, mode, present]
            frontend.append(bool(run(r)[0, 0]))
    r = clean()
    r[0, [1, 6]] = [3, 100]
    return {
        "pass_age": timers[0],
        "fail_age": timers[1],
        "masks": masks,
        "velocity_weights": [v[0, 12], v[1, 12] / v[0, 12]],
        "lane_accept": accept,
        "frontend_accept": frontend,
        "metres_per_cm": run(r)[0, 22] / 100,
    }


class Lane:
    def __init__(self):
        self.good = self.valid = self.reset = False
        self.flags = np.zeros(9, bool)
        self.prev = np.zeros(2)
        self.origin = np.zeros(3)
        self.drift = self.v = self.h = self.ref = self.var = 0.0
        self.last = self.passed = self.failed = self.mag = self.mag_calls = 0
        self.earth = np.zeros(3)

    def assign(self, loc, m, harmonic):
        if self.valid:
            return False
        self.valid = True
        self.origin = loc.copy()
        self.ref = m["metres_per_cm"] * loc[2]
        self.earth = harmonic(int(loc[0]))
        return True

    def acquire(self, r, m, geometry, harmonic, common, ignore_wait):
        self.qualify(r, m, geometry)
        if self.valid:
            return common
        if common is not None:
            self.assign(common, m, harmonic)
        elif self.good or (ignore_wait and not self.flags.any()):
            loc = r[4:7].copy()
            if int(r[20]) & 2:
                loc[2] += int(100 * r[24])
            self.assign(loc, m, harmonic)
            self.ref = m["metres_per_cm"] * r[6] + r[25]
            self.var = r[26] ** 2
            self.mag_calls += 1
        return self.origin.copy() if self.valid else None

    def qualify(self, r, m, geometry):
        now = int(r[2])
        flags = int(r[20])
        ground = flags & 1
        if flags & 2 and flags & 4 and not flags & 8:
            self.good = True
            return
        scale = float(F(0.01)) * r[19] * (float(F(1.3)) if self.good else 1)
        bad_yaw = max(r[21:24]) > 1
        if not bad_yaw or not flags & 32:
            self.mag = now
        if (now - self.mag) % MOD > 5000 and not flags & 16:
            self.reset = True
            self.mag = now
        dt = np.clip(F((int(r[3]) - self.last) % MOD) * F(0.001), 0.01, 10)
        self.last = int(r[3])
        ne = gps_geometry.project_location([*self.prev, *r[4:6]], geometry)
        self.prev = r[4:6].copy()
        self.drift = min(10.0, (self.drift + np.linalg.norm(ne)) * (1 - float(dt) / 10))
        w, b = m["velocity_weights"]
        if ground:
            if r[14]:
                self.v = np.clip(w * r[15] + b * self.v, -10, 10)
            self.h = np.clip(w * np.linalg.norm(r[16:18]) + b * self.h, -10, 10)
        self.flags = np.asarray(
            [
                ground and self.drift > 3 * scale,
                ground and r[14] and abs(self.v) > float(F(0.3)) * scale,
                ground and abs(self.h) > float(F(0.3)) * scale,
                r[9] and F(r[10]) > 5 * scale,
                r[11] and F(r[12]) > 7.5 * scale,
                r[13] > scale,
                r[8] > 250,
                r[7] < 6,
                bad_yaw,
            ],
            bool,
        ) & ((int(r[18]) & np.array(m["masks"])) != 0)
        if not self.failed:
            self.failed = now
        if self.flags.any():
            self.failed = now
        else:
            self.passed = now
        if not self.good and (now - self.failed) % MOD >= m["pass_age"]:
            self.good = True
        elif self.good and (now - self.passed) % MOD >= m["fail_age"]:
            self.good = False


def predict(rows, m, *, ignore_wait=False):
    geometry = json.loads((HERE / "checkpoints/053/model.json").read_text())
    harmonic = HarmonicModel.unpack(
        json.loads((HERE / "checkpoints/015/results.json").read_text())["model"]
    )
    lanes = [Lane(), Lane()]
    common = None

    def assign(c, loc):
        nonlocal common
        ok = c.assign(loc, m, harmonic)
        if ok:
            common = loc.copy()
        return ok

    def permitted(r, j):
        return m["lane_accept"][2 * ((int(r[31]) >> j) & 1) + ((int(r[32]) >> j) & 1)]

    results = []
    for r in rows:
        i = int(r[0])
        c = lanes[i]
        loc = r[4:7].copy()
        ret = -1
        if r[1] == 0:
            common = c.acquire(r, m, geometry, harmonic, common, ignore_wait)
        elif r[1] == 1:
            ret = False
            if common is None and m["frontend_accept"][2 * int(r[30]) + int(r[33])]:
                for j, lane in enumerate(lanes):
                    if permitted(r, j):
                        ret |= assign(lane, loc)
        elif r[1] == 2:
            ret = permitted(r, i) and assign(c, loc)
        else:
            ret = assign(c, loc)
        results.append(
            [
                ret,
                c.good,
                *c.flags,
                c.drift,
                c.v,
                c.h,
                c.failed,
                c.passed,
                c.mag,
                c.reset,
                c.valid,
                *c.origin,
                c.ref,
                c.var,
                *c.earth,
                common is not None,
                *(common if common is not None else [0, 0, 0]),
                c.mag_calls,
                lanes[0].valid,
                lanes[1].valid,
                c.last,
            ]
        )
    return np.array(results)


def episode(rng, index):
    n = 256
    r = clean(n)
    t = np.cumsum(rng.integers(80, 650, n)) + (MOD - 8000 if index % 2 else 1000)
    r[:, 2] = t % MOD
    r[:, 3] = (t - rng.integers(20, 70, n)) % MOD
    r[:, 0] = rng.integers(0, 2, n)
    home = rng.integers(
        [-750000000, -1799999900, -15000], [750000000, 1799999900, 150000]
    )
    r[:, 4:7] = home + rng.integers(-7, 8, (n, 3))
    r[:, 24:27] = rng.uniform(-4, 4, (n, 3))
    r[:, 26] = abs(r[:, 26])
    # A clean acquisition interval, a contiguous outage, and independently
    # varied fault combinations on either side of the transition.
    for start, end in [(0, 24), (120, 256)]:
        v = r[start:end]
        size = len(v)
        v[:, 7] = rng.integers(3, 11, size)
        v[:, 8] = rng.integers(80, 450, size)
        v[:, 9:15] = rng.uniform(0, 12, (size, 6))
        v[:, [9, 11, 14]] = rng.integers(0, 2, (size, 3))
        v[:, 15:18] = rng.uniform(-8, 8, (size, 3))
        v[:, 18] = rng.integers(0, 256, size)
        v[:, 19] = rng.integers(50, 200, size)
        v[:, 21:24] = rng.uniform(0, 1.5, (size, 3))
        v[:, 4:6] += rng.integers(-500, 500, (size, 2))
    r[85:120, 7] = 3
    r[:, 20] = np.where(np.arange(n) < 75, 1 + 8 + 32, 2 + 8 + 16 + 32)
    if index % 4 == 1:
        r[34:72, 20] = 2 + 4
    if index % 4 == 2:
        r[25:75, 20] = 2 + 8 + 32
    if index % 4 == 3:
        r[4:15, 1] = rng.choice([1, 2, 3], 11)
    r[:, 30] = rng.integers(0, 4, n)
    r[:, 31:33] = rng.integers(0, 4, (n, 2))
    r[:, 33] = rng.integers(0, 2, n)
    r[161::17, 1] = 1
    return r


def evaluate(run, model):
    rng = np.random.default_rng(5401)
    worst = np.zeros(35)
    failed = control = adoptions = 0
    first = None
    example = None
    for ep in range(32):
        rows = episode(rng, ep)
        ref = run(rows)
        got = predict(rows, model)
        wrong = predict(rows, model, ignore_wait=True)
        err = np.abs(ref - got)
        failures = np.flatnonzero(np.any(err > ATOL, axis=1))
        failed += len(failures)
        worst = np.maximum(worst, err.max(axis=0))
        control += int(np.any(ref[:, 18:22] != wrong[:, 18:22], axis=1).sum())
        adoptions += int(np.diff(ref[:, 32:34], axis=0, prepend=np.zeros((1, 2))).sum())
        if len(failures) and first is None:
            j = int(failures[0])
            first = {
                "episode": ep,
                "frame": j,
                "root_columns": np.flatnonzero(err[j] > ATOL).tolist(),
                "native": ref[j].tolist(),
                "fitted": got[j].tolist(),
            }
        hits = np.flatnonzero((ref[:, 31] > 0) & (ref[:, 18] == 1))
        if len(hits) and example is None:
            j = int(hits[0])
            example = {
                "episode": ep,
                "frame": j,
                "time_ms": rows[j, 2],
                "native": ref[j, 18:27].tolist(),
                "fitted": got[j, 18:27].tolist(),
            }
    return {
        "seed": 5401,
        "frames": 8192,
        "failures": failed,
        "first_failure": first,
        "max_errors": worst.tolist(),
        "lane_origins": adoptions,
        "no_wait_origin_errors": control,
        "example": example,
    }


def boundary_checks(run, model):
    rows = clean(5)
    rows[:, 2] = rows[:, 3] = [1000, 11000, 11001, 16001, 16002]
    rows[-2:, 7] = 1
    reference = run(rows)
    np.testing.assert_array_equal(reference[:, 1], [0, 0, 1, 1, 0])
    np.testing.assert_allclose(predict(rows, model), reference, rtol=0, atol=ATOL)

    # Lane two can change the shared origin after lane one has latched its own.
    setters = clean(3)
    setters[:, 0] = [0, 1, 0]
    setters[:, 1] = 3
    setters[:, 4:7] = [[8000, 1000, 300], [5000, 4000, 200], [50, 50, 50]]
    reference = run(setters)
    np.testing.assert_array_equal(reference[-1, 19:22], setters[0, 4:7])
    np.testing.assert_array_equal(reference[-1, 28:31], setters[1, 4:7])
    np.testing.assert_allclose(predict(setters, model), reference, rtol=0, atol=ATOL)
    return {"readiness": [False, False, True, True, False], "frames": 8}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    run, hashes = oracle(args.source, args.inventory, args.out)
    path = args.out / "model.json"
    if not args.replay:
        path.write_text(json.dumps(fit(run), indent=2) + "\n")
    result = {
        "revision": SOURCE_REV,
        "members": hashes,
        "boundary_checks": boundary_checks(run, json.loads(path.read_text())),
        **evaluate(run, json.loads(path.read_text())),
    }
    report = args.out / "results.json"
    if args.replay:
        if result != json.loads(report.read_text()):
            raise ValueError("frozen replay differs")
    else:
        report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    if result["failures"]:
        raise SystemExit(1)
