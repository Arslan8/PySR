"""Query native height selection and compare independent stateful trajectories."""

import argparse
import ctypes as ct
import gzip
import json
from itertools import product
from pathlib import Path

import numpy as np
from baro_arrivals import MOD, packets
from covariance_input import definition
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.expressions import evaluate as evaluate_expression

HERE = Path(__file__).parent
ATOL = 1e-9


def oracle(source, inventory, out):
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as stream:
        entries = list(map(json.loads, stream))
    signatures = [
        "NavEKF2_core::" + n + "()"
        for n in ("readBaroData", "calcFiltBaroOffset", "selectHeightForFusion")
    ]
    members = []
    for sig in signatures:
        (entry,) = [e for e in entries if e["signature"] == sig]
        members.append(definition(source, entry).decode())
    (clamp,) = [
        e
        for e in entries
        if e["path"].endswith("/AP_Math.cpp")
        and e["signature"].startswith("constrain_value_line(")
    ]
    headers = source / "libraries/AP_NavEKF2"
    core = (headers / "AP_NavEKF2_core.h").read_text().splitlines()
    params = (headers / "AP_NavEKF2.h").read_text().splitlines()
    constants = [params[i - 1] for i in (383, 384, 389, 397)]
    text = Path(__file__).with_suffix(".cpp.in").read_text()
    for k, v in {
        "MEMBERS": "\n".join(members),
        "CLAMP": "template<typename T>\n" + definition(source, clamp).decode(),
        "SOURCE_IDS": "\n".join(core[46:51]),
        "CONSTANTS": "\n".join(constants),
    }.items():
        text = text.replace("@" + k + "@", v)
    out.mkdir(parents=True, exist_ok=True)
    wrapper = out / "selection.cpp"
    wrapper.write_text(text)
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
    arr = np.ctypeslib.ndpointer(np.float64, ndim=2, flags="C_CONTIGUOUS")
    call = bind("selection", ct.c_bool, arr, ct.c_uint, ct.c_uint32, ct.c_uint8, arr)

    def run(rows, start, initial):
        rows = np.ascontiguousarray(rows, dtype=float)
        if rows.ndim != 2 or rows.shape[1] != 21 or initial not in (0, 2):
            raise ValueError("expected 21 channels and barometer or GPS initial mode")
        data = np.zeros((len(rows), 13))
        if not call(rows, len(rows), start, initial, data):
            raise MemoryError("observation ring allocation failed")
        return data

    return run, entry["body_hash"]


def fit(run):
    def probe(age, initial=0, config=2, origin=1, good=1, vv=0, timeout=0):
        r = np.zeros(21)
        r[[0, 1, 2, 4, 5, 6, 7, 18, 19]] = [
            10000,
            10000,
            10000,
            config,
            10000 - age,
            origin,
            good,
            vv,
            timeout,
        ]
        return run([r], 9990, initial)[0]

    # Find changes in the integer-age response for each starting source.
    edges = set()
    for initial in (0, 2):
        previous = probe(0, initial)[0]
        for age in range(1, 3002):
            now = probe(age, initial)[0]
            if now != previous:
                edges.add(age)
            previous = now
    ages = [0, *sorted(edges)]
    transitions = []
    for old, cfg, origin, good in product((0, 2), (0, 2), range(2), range(2)):
        transitions.append([int(probe(age, old, cfg, origin, good)[0]) for age in ages])
    retry = [int(probe(0, vv=v, timeout=t)[10]) for v, t in product(range(2), repeat=2)]
    return {"age_edges": ages[1:], "transitions": transitions, "retry_ms": retry}


def predict(
    rows, start, initial, model, baro_model, *, forget=False, variance_tree=None
):
    source = initial
    last = start
    offset = floor = height = noise = z = delayed_height = delayed_stamp = 0.0

    def arrivals():
        for r in rows:
            yield r[2], r[3], r[1], 20, 10, r[14], r[17], floor, 1

    out = []
    learned_variance = None
    if variance_tree is not None:
        inputs = np.asarray(rows)[:, [12, 14, 15]].copy()
        inputs[:, 0] = np.clip(inputs[:, 0].astype(np.float32), np.float32(0.1), 10)
        learned_variance = evaluate_expression(variance_tree, inputs, {})
    for i, (r, packet) in enumerate(
        zip(rows, packets(arrivals(), 4, start, baro_model))
    ):
        (
            now,
            _horizon,
            stamp,
            _alt,
            cfg,
            gps,
            origin,
            good,
            ready,
            gps_h,
            acc,
            gps_noise,
            baro_noise,
            down,
            takeoff,
            touch,
            armed,
            slip,
            vv,
            timeout,
            passed,
        ) = r
        age = (int(now) - int(gps)) % MOD
        idx = (
            (0 if forget else int(source == 2)) * 8
            + int(cfg == 2) * 4
            + int(origin) * 2
            + int(good)
        )
        source = model["transitions"][idx][
            int(np.searchsorted(model["age_edges"], age, side="right"))
        ]
        admit, _, _, baro, ts, h = packet
        if admit:
            last = stamp
        if baro:
            delayed_height, delayed_stamp = h, ts
            if source != 0:
                offset += float(np.float32(0.1)) * np.clip(h + down - offset, -5, 5)
            if not takeoff:
                floor += (h - floor) * (0.1 / (0.1 + 0.5))
        fuse = False
        if source == 2 and ready:
            height = gps_h
            z = -height
            fuse = True
            lower = float(np.float32(1.5) * np.float32(gps_noise))
            sigma = (
                np.clip(acc, lower, 100)
                if acc > 0
                else np.clip(lower, float(np.float32(0.1)), 10)
            )
            noise = float(sigma) ** 2
        elif source == 0 and baro:
            height = h - offset
            z = -height
            fuse = True
            if learned_variance is None:
                noise = float(np.clip(np.float32(baro_noise), np.float32(0.1), 10)) ** 2
                if takeoff or touch:
                    noise *= 4
            else:
                noise = learned_variance[i]
            if armed and takeoff and not slip:
                height = max(height, floor)
        retry = model["retry_ms"][2 * int(vv) + int(timeout)]
        out.append(
            [
                source,
                baro,
                delayed_stamp,
                delayed_height,
                offset,
                floor,
                fuse,
                height,
                z,
                noise,
                retry,
                (int(now) - int(passed)) % MOD > retry,
                last,
            ]
        )
    return np.array(out)


def episode(rng, start, n):
    now = start + np.cumsum(rng.integers(1, 55, n))
    baro = np.maximum.accumulate(np.where(rng.random(n) < 0.6, now, start))
    a = rng.choice([0, 499, 500, 501, 1999, 2000, 2001, 2002, 3000], n)
    retry_age = rng.choice([4999, 5000, 5001, 9999, 10000, 10001], n)
    return np.column_stack(
        (
            now % MOD,
            (now - rng.integers(0, 80, n)) % MOD,
            baro % MOD,
            rng.normal(0, 20, n),
            rng.choice([0, 2, 2, 2], n),
            (now - a) % MOD,
            rng.integers(0, 2, (n, 3)),
            rng.normal(0, 15, n),
            rng.uniform(-3, 120, n),
            rng.uniform(0.02, 8, n),
            rng.uniform(0.02, 12, n),
            rng.normal(0, 8, n),
            rng.integers(0, 2, (n, 6)),
            (now - retry_age) % MOD,
        )
    )


def evaluate(run, model):
    baro = json.loads((HERE / "checkpoints/050/model.json").read_text())
    rng = np.random.default_rng(5101)
    failures = control = switches = 0
    worst = np.zeros(13)
    exact = [0, 1, 2, 6, 10, 11, 12]
    first = None
    counts = np.zeros((2, 2), int)
    for i in range(32):
        start = 10000 if i % 2 else MOD - 500
        initial = 2 if i % 3 else 0
        rows = episode(rng, start, 256)
        ref = run(rows, start, initial)
        got = predict(rows, start, initial, model, baro)
        wrong = predict(rows, start, initial, model, baro, forget=True)
        diff = np.abs(ref - got)
        bad = np.flatnonzero(
            np.any(diff > ATOL, axis=1) | np.any(ref[:, exact] != got[:, exact], axis=1)
        )
        worst = np.maximum(worst, diff.max(axis=0))
        switches += int(np.count_nonzero(np.diff(ref[:, 0], prepend=initial)))
        np.add.at(counts, ((ref[:, 0] == 2).astype(int), ref[:, 6].astype(int)), 1)
        control += int(np.sum(wrong[:, 0] != ref[:, 0]))
        if len(bad) and first is None:
            j = int(bad[0])
            first = {
                "episode": i,
                "frame": j,
                "native": ref[j].tolist(),
                "fitted": got[j].tolist(),
            }
        failures += len(bad)
    return {
        "frames": 8192,
        "failed_frames": failures,
        "first_failure": first,
        "max_errors": worst.tolist(),
        "source_changes": switches,
        "baro_gps_by_skip_fuse": counts.tolist(),
        "memoryless_wrong_source": control,
    }


def coupled_inputs(rng, clocks):
    """Generate sensor inputs once; each trajectory supplies timing and down position."""
    start = int(clocks[0])
    rows = episode(rng, start, len(clocks))
    latest = gps_stamp = start
    altitude = gps_h = 0.0
    for i, clock in enumerate(clocks):
        if rng.random() < 0.15:
            latest, altitude = clock, rng.normal(0, 2)
        if rng.random() < 0.03:
            gps_stamp, gps_h = clock, rng.normal(0, 2)
        rows[i, [0, 2, 3, 5, 9, 20]] = [
            clock,
            latest,
            altitude,
            gps_stamp,
            gps_h,
            clock,
        ]
    return rows


class CoupledSelector:
    def __init__(self, rows, run):
        self.rows = rows
        self.run = run
        self.calls = []
        self.outputs = []

    def __call__(self, i, horizon, down):
        row = self.rows[i].copy()
        row[[1, 13]] = horizon, down
        self.calls.append(row)
        # Re-evaluate the prefix from a clean state, including only this
        # trajectory's inputs. This also isolates the serial native ring.
        output = self.run(self.calls, int(self.rows[0, 0]), 0)[-1]
        self.outputs.append(output)
        z = np.zeros(6)
        z[5] = output[8]
        return z, output[9], 4 * int(output[6])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "inventory", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    run, digest = oracle(args.source, args.inventory, args.out)
    path = args.out / "model.json"
    if not args.replay:
        path.write_text(json.dumps(fit(run), indent=2) + "\n")
    result = {
        "revision": SOURCE_REV,
        "body_hash": digest,
        "seed": 5101,
        **evaluate(run, json.loads(path.read_text())),
    }
    report = args.out / "results.json"
    if args.replay:
        if result != json.loads(report.read_text()):
            raise ValueError("replay differs")
    else:
        report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    if result["failed_frames"]:
        raise SystemExit(1)
