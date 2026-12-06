"""Fit timing cutoffs by querying native barometer ingress and packet recall."""

import argparse
import ctypes as ct
import gzip
import json
from collections import deque
from pathlib import Path

import numpy as np
from covariance_input import definition
from native import compile_library
from run import SOURCE_REV

MOD = 2**32


def oracle(source, inventory, out):
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as stream:
        (entry,) = [
            row
            for row in map(json.loads, stream)
            if row["signature"] == "NavEKF2_core::readBaroData()"
        ]
    template = Path(__file__).with_suffix(".cpp.in").read_text()
    out.mkdir(parents=True, exist_ok=True)
    wrapper = out / "barometer.cpp"
    wrapper.write_text(template.replace("@MEMBER@", definition(source, entry).decode()))
    bind = compile_library(
        source,
        out,
        "AP_NavEKF/EKF_Buffer.cpp",
        wrapper.resolve(),
        extra_flags=(
            "-DAP_INTERNALERROR_ENABLED=0",
            "-DAPM_BUILD_DIRECTORY=APM_BUILD_ArduCopter",
        ),
    )
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    call = bind("arrivals", ct.c_int, array, ct.c_int, ct.c_uint8, ct.c_uint32, array)

    def run(rows, capacity=4, start=1000):
        if not 1 <= capacity <= 255:
            raise ValueError("invalid buffer capacity")
        rows = np.ascontiguousarray(rows, dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != 9:
            raise ValueError("expected nine input columns")
        output = np.zeros((len(rows), 6))
        if call(rows, len(rows), capacity, start, output):
            raise MemoryError("native buffer allocation failed")
        return output

    return run, entry["body_hash"]


def fit(run):
    accept, recall = [], []
    for offset in range(161):
        row = [1000 + offset, 4, 1000, 0, 0, 0, 0, 0, 0]
        accept.append(bool(run([row])[0, 0]))
        first = [1200, 4, 1100, 0, 0, 0, 0, 0, 0]
        last = [1200, 4, 1200 + offset, 0, 0, 0, 0, 0, 1]
        recall.append(bool(run([first, last])[1, 3]))
    minimum, limit = accept.index(True), recall.index(False)
    if accept != [i >= minimum for i in range(161)] or recall != [
        i < limit for i in range(161)
    ]:
        raise ValueError("threshold family failed calibration")
    return {"minimum_interval_ms": minimum, "exclusive_age_limit_ms": limit}


def packets(rows, capacity, start, model, *, newest=False):
    pending = deque(maxlen=capacity)
    time, height = 0, 0.0
    for stamp, altitude, horizon, delay, period, takeoff, slip, floor, request in rows:
        stamp, horizon = int(stamp), int(horizon)
        admit = (stamp - start) % MOD >= model["minimum_interval_ms"]
        if admit:
            start = stamp
            height = float(np.float32(altitude))
            if takeoff and not slip:
                height = max(height, floor)
            time = max((stamp - int(delay) - int(period) // 2) % MOD, horizon)
            pending.append((time, height))
        selected = None
        if request and pending and newest:
            selected = pending[-1]
            pending.clear()
        elif request:
            while pending:
                age = (horizon - pending[0][0]) % MOD
                if age >= MOD // 2:
                    break
                packet = pending.popleft()
                if age < model["exclusive_age_limit_ms"]:
                    selected = packet
        yield admit, time, height, selected is not None, *(selected or (0, 0))


def predict(rows, capacity, start, model, *, newest=False):
    return np.asarray(list(packets(rows, capacity, start, model, newest=newest)))


def evaluate(run, model):
    rng = np.random.default_rng(5001)
    failures = control = admitted = recalled = 0
    first = example = None
    for i in range(32):
        start = MOD - 1500 if i % 2 else 1000
        stamps = start + np.cumsum(rng.choice([0, 1, 69, 70, 71, 90, 180], 256))
        horizon = np.maximum.accumulate(stamps - rng.integers(0, 400, 256))
        rows = np.column_stack(
            (
                stamps % MOD,
                rng.normal(0, 10, 256),
                horizon % MOD,
                rng.integers(0, 180, 256),
                rng.integers(1, 40, 256),
                rng.integers(0, 2, (256, 2)),
                rng.normal(size=256),
                rng.random(256) < 0.25,
            )
        )
        capacity = 1 + i % 8
        truth = run(rows, capacity, start)
        fitted = predict(rows, capacity, start, model)
        wrong = predict(rows, capacity, start, model, newest=True)
        bad = np.flatnonzero(np.any(truth != fitted, axis=1))
        failures += len(bad)
        admitted += int(truth[:, 0].sum())
        recalled += int(truth[:, 3].sum())
        control += int(np.any(truth[:, 3:] != wrong[:, 3:], axis=1).sum())
        if len(bad) and first is None:
            j = int(bad[0])
            first = {
                "episode": i,
                "frame": j,
                "native": truth[j].tolist(),
                "fitted": fitted[j].tolist(),
            }
        if example is None:
            j = int(np.flatnonzero(truth[:, 3])[0])
            example = {
                "episode": i,
                "frame": j,
                "native": truth[j].tolist(),
                "fitted": fitted[j].tolist(),
            }
    return {
        "seed": 5001,
        "frames": 8192,
        "admitted": admitted,
        "recalled": recalled,
        "failed_frames": failures,
        "newest_control_failed_frames": control,
        "first_failure": first,
        "example": example,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    run, digest = oracle(args.source, args.inventory, args.out)
    model_path = args.out / "model.json"
    if not args.replay:
        model_path.write_text(json.dumps(fit(run), indent=2) + "\n")
    results = dict(
        revision=SOURCE_REV,
        member_sha256=digest,
        **evaluate(run, json.loads(model_path.read_text())),
    )
    report = args.out / "results.json"
    if args.replay:
        if results != json.loads(report.read_text()):
            raise ValueError("replay differs")
    else:
        report.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results))
    if results["failed_frames"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
