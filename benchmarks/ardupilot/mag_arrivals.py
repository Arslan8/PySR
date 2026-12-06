"""Replay one native compass reader and delayed ring on numeric arrivals."""

import argparse
import ctypes as ct
import gzip
import json
from collections import deque
from pathlib import Path

import numpy as np
from covariance_input import definition
from native import compile_library

MOD = 2**32
SIGNATURE = "NavEKF2_core::readMagData()"


def oracle(source, inventory, out):
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as f:
        entries = {e["signature"]: e for e in map(json.loads, f)}
    names = [SIGNATURE, "NavEKF2_core::use_compass(void) const"]
    body = "\n".join(definition(source, entries[s]).decode() for s in names)
    out.mkdir(parents=True, exist_ok=True)
    wrapper = out.resolve() / "arrivals.cpp"
    wrapper.write_text(
        Path(__file__).with_suffix(".cpp.in").read_text().replace("@MEMBERS@", body)
    )
    bind = compile_library(
        source,
        out,
        ("AP_NavEKF/EKF_Buffer.cpp", "AP_Math/vector3.cpp", "AP_Math/AP_Math.cpp"),
        wrapper,
        extra_flags=(
            "-DAP_INTERNALERROR_ENABLED=0",
            "-DAPM_BUILD_DIRECTORY=APM_BUILD_ArduCopter",
        ),
    )
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    call = bind("arrivals", ct.c_int, arr, ct.c_int, ct.c_uint8, ct.c_uint32, arr)

    def run(rows, capacity, start):
        rows = np.ascontiguousarray(rows, dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != 16 or not 1 <= capacity <= 255:
            raise ValueError("invalid compass arrival stream or buffer capacity")
        output = np.zeros((len(rows), 14))
        if call(rows, len(rows), capacity, start, output):
            raise MemoryError("native compass buffer")
        return output

    return run, entries[SIGNATURE]["body_hash"]


def fit(run):
    # Identify the first accepted elapsed microsecond, then probe a unit field.
    def probe(interval, age=0):
        r = [interval, 200, 200 + age, 0, 0, 1, 1, 1, 1, 1, -2, 3, 0, 0, 0, 1]
        return run([r], 4, 0)[0]

    def boundary(lo, hi, predicate):
        if predicate(lo) or not predicate(hi):
            raise ValueError("threshold outside calibration interval")
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if predicate(mid):
                hi = mid
            else:
                lo = mid
        return hi

    interval = boundary(0, 200000, lambda i: bool(probe(i)[0]))
    limit = boundary(0, 300, lambda age: not probe(interval, age)[9])
    return {
        "minimum_update_us": interval,
        "exclusive_age_ms": limit,
        "scale": probe(interval)[10],
    }


def generate(now, ep, seed, challenge=True):
    rng = np.random.default_rng([seed, ep])
    n = len(now)
    clock = (int(now[0]) * 1000 + rng.integers(0, 40000)) % MOD
    cadence = (
        rng.choice([0, 1000, 10000, 23000, 70000, 70001], n)
        if challenge
        else rng.choice([0, 5000, 10000, 15000, 20000], n)
    )
    rows = np.zeros((n, 16))
    rows[:, 0] = (clock + np.cumsum(cadence)) % MOD
    rows[:, 1] = now
    rows[:, 2] = (
        now.astype(np.int64) - (40 if not challenge else rng.integers(0, 160, n))
    ) % MOD
    rows[:, 3] = 25
    rows[:, 4] = 10
    rows[:, 5] = 1
    if challenge and ep % 4 == 0:
        rows[3 * n // 4, 5] = 0
    rows[:, 6:9] = rng.random((n, 3)) > [0.15, 0.1, 0.35]
    rows[:, 9:12] = rng.normal(0, 350, (n, 3))
    rows[:, 12:15] = rng.integers(-8, 9, ((n + 30) // 31, 3)).repeat(31, axis=0)[:n]
    rows[:, 15] = rng.random(n) > 0.65 if challenge else 1
    return rows, clock


def predict(rows, capacity, last, model, *, newest=False):
    fifo = deque(maxlen=capacity)
    failed = consistent = reset = False
    prev_offsets = None
    read = 0
    body = [1, 2, 3]
    result = []
    for r in rows:
        stamp, now, horizon, delay, dt = map(int, r[:5])
        failed = failed or not r[5]
        admit = (
            not failed
            and r[6]
            and r[7]
            and (stamp - last) % MOD >= model["minimum_update_us"]
        )
        if admit:
            offsets = r[12:15].astype(np.float32)
            if prev_offsets is not None and np.any(offsets != prev_offsets):
                fifo.clear()
                reset = True
                body = [0, 0, 0]
            prev_offsets = offsets
            last, read, consistent = stamp, now, r[8]
            fifo.append(
                (
                    (now - delay - dt // 2) % MOD,
                    r[9:12].astype(np.float32).astype(float) * model["scale"],
                )
            )
        chosen = None
        if r[15] and fifo and newest:
            chosen = fifo[-1]
            fifo.clear()
        elif r[15]:
            while fifo:
                age = (horizon - fifo[0][0]) % MOD
                if age >= MOD // 2:
                    break
                item = fifo.popleft()
                if age < model["exclusive_age_ms"]:
                    chosen = item
        time, field = chosen if chosen is not None else (0, (0, 0, 0))
        result.append(
            [
                admit,
                last,
                read,
                failed,
                consistent,
                reset,
                *body,
                chosen is not None,
                *field,
                time,
            ]
        )
    return np.array(result)


def assess(args):
    run, digest = oracle(args.source, args.inventory, args.out / "native")
    path = args.out / "results.json"
    model = json.loads(path.read_text())["model"] if args.replay else fit(run)
    failures = control = admissions = recalls = 0
    first = None
    for ep in range(32):
        now = (np.arange(256) * 10 + (MOD - 800 if ep % 2 else 300000)) % MOD
        rows, start = generate(now, ep, 5901)
        capacity = 1 + ep % 8
        native = run(rows, capacity, start)
        fitted = predict(rows, capacity, start, model)
        wrong = predict(rows, capacity, start, model, newest=True)
        bad = np.flatnonzero(np.any(native != fitted, axis=1))
        failures += len(bad)
        if len(bad) and first is None:
            j = int(bad[0])
            first = {
                "episode": ep,
                "frame": j,
                "native": native[j].tolist(),
                "fitted": fitted[j].tolist(),
            }
        control += int(np.any(native[:, 9:] != wrong[:, 9:], axis=1).sum())
        admissions += int(native[:, 0].sum())
        recalls += int(native[:, 9].sum())
    report = {
        "body_hash": digest,
        "model": model,
        "seed": 5901,
        "frames": 8192,
        "failed_frames": failures,
        "first": first,
        "admissions": admissions,
        "recalls": recalls,
        "newest_control_failed_frames": control,
    }
    if args.replay:
        if json.loads(path.read_text()) != report:
            raise ValueError("different replay")
    else:
        path.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    if failures or not control or not recalls:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "inventory", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--replay", action="store_true")
    assess(p.parse_args())
