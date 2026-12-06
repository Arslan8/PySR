"""Fit and test the GPS height/quality input path at an established origin."""

import argparse
import ctypes as ct
import gzip
import json
from collections import deque
from pathlib import Path

import gps_geometry
import numpy as np
from baro_arrivals import MOD
from covariance_input import definition
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.expressions import evaluate as evaluate_expression

HERE = Path(__file__).parent
F = np.float32
EXACT = [0, 1, 2, 8, 11, 12, 13, 14, 15, 16, 17, 18]
ATOL = 1e-9


def oracle(source, inventory, out, *, spatial=False):
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as stream:
        entries = list(map(json.loads, stream))

    def member(name):
        (row,) = [e for e in entries if e["signature"] == name]
        return row, definition(source, row).decode()

    quality, body = member("NavEKF2_core::calcGpsGoodForFlight(void)")
    gps, reader = member("NavEKF2_core::readGpsData()")
    lines = reader.splitlines()

    def section(lo, hi):
        return "\n".join(lines[lo - gps["line"] : hi - gps["line"] + 1])

    # Keep the measurement/accuracy code and height conversion verbatim.
    # Origin establishment and prealignment checks precede this measured domain.
    read = "\n".join(
        (
            section(491, 577),
            section(582, 583),
            "const auto &gpsloc=gps.loc;",
            section(640, 659),
        )
    )
    (clamp,) = [
        e
        for e in entries
        if e["path"].endswith("/AP_Math.cpp")
        and e["signature"].startswith("constrain_value_line(")
    ]
    out.mkdir(parents=True, exist_ok=True)
    wrapper = out / "gps.cpp"
    wrapper.write_text(
        Path(__file__)
        .with_suffix(".cpp.in")
        .read_text()
        .replace("@CLAMP@", definition(source, clamp).decode())
        .replace("@QUALITY@", body)
        .replace("@READ@", read)
        .replace(
            "@LOCATION@",
            "\n".join(gps_geometry.location_definitions(lambda sig: member(sig)[1])),
        )
    )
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
    fn = bind(
        "arrivals", ct.c_bool, arr, ct.c_uint, ct.c_uint32, arr, ct.c_bool, ct.c_bool
    )

    def run(rows, start, *, reset=True):
        rows = np.ascontiguousarray(rows, dtype=float)
        if rows.ndim != 2 or rows.shape[1] != (28 if spatial else 21):
            raise ValueError("incorrect receiver input width")
        y = np.empty((len(rows), 25 if spatial else 20))
        if not fn(rows, len(rows), start, y, spatial, reset):
            raise MemoryError("native GPS FIFO")
        return y

    return run, quality["body_hash"], gps["body_hash"]


def probe(stamps):
    r = np.zeros((len(stamps), 21))
    r[:, 0] = r[:, 1] = r[:, 2] = stamps
    r[:, 3] = 3
    r[:, 10] = 1
    return r


def fit_accuracy(run):
    # Identify per-output saturation and configuration dependence by interventions.
    r = probe([12000])
    r[0, [10, 12, 14]] = 1
    r[0, [11, 13, 15]] = 1024
    caps = run(r, 0)[0, 4:7].tolist()
    r[0, [11, 13, 15]] = 0
    floors = []
    for column in (16, 17):
        r[0, 16:18] = 0
        r[0, column] = 1
        floors.append(run(r, 0)[0, 4:7])
    floors = np.asarray(floors).T
    if np.any(np.count_nonzero(floors, axis=1) != 1):
        raise ValueError("single-input floor family failed")
    r = probe([12000, 12128])
    r[:, 11] = [16, 0]
    response = run(r, 0)
    rate = (1 - response[1, 4] / response[0, 4]) / 128
    # Compete memoryless, additive, interpolated and peak-response families
    # on the speed channel only. The other channels receive the winning rule.
    rng = np.random.default_rng(5200)
    r = probe(12000 + np.cumsum(rng.integers(72, 800, 128)))
    r[:, 11] = rng.uniform(0, 20, len(r))
    expected = run(r, 0)[:, 4]
    losses = {}
    for name in ("raw", "add", "interpolate", "peak"):
        prev = 0.0
        estimates = []
        for row, delta in zip(r, np.diff(r[:, 2], prepend=0)):
            a = min(float(F(rate) * F(delta)), 1.0)
            prev = accuracy_value(name, prev, float(F(row[11])), a, 0, caps[0])
            estimates.append(prev)
        losses[name] = float(np.square(estimates - expected).mean())
    return {
        "rule": min(losses, key=losses.get),
        "training_mse": losses,
        "rate_per_ms": rate,
        "caps": caps,
        "floor_inputs": (16 + floors.argmax(axis=1)).tolist(),
        "floor_scales": floors.max(axis=1).tolist(),
    }


def accuracy_value(rule, previous, raw, alpha, lo, hi):
    retained = previous * (1 - alpha)
    if rule == "peak":
        value = max(retained, raw)
    elif rule == "interpolate":
        value = retained + alpha * raw
    elif rule == "add":
        value = retained + raw
    elif rule == "raw":
        value = raw
    else:
        raise ValueError("unknown envelope rule")
    return max(lo, min(hi, value))


def fit(run):
    base = 12000

    def one(age, fix=3):
        r = probe([base + age])
        r[:, 3] = fix
        return run(r, base)[0]

    minimum = next(a for a in range(256) if one(a)[0] != base)
    quality = next(a for a in range(7) if one(minimum, a)[0] != base)
    r = probe([base, base + 100])
    r[:, 11] = [10, 0]
    y = run(r, 0)
    alpha = y[0, 9] / 10
    tau = round(float(F(100) * F(0.001)) / (1 - y[1, 10] / y[0, 10]), 6)

    def status(age, fail):
        stamps = (
            [base, base + 11000, base + 11000 + age] if fail else [base, base + age]
        )
        r = probe(stamps)
        if fail:
            r[-1, 18] = 1
        return run(r, 0)[-1, 12]

    def first_transition(fail):
        lo, hi = 71, 20000
        while lo < hi:
            mid = (lo + hi) // 2
            if bool(status(mid, fail)) != fail:
                hi = mid
            else:
                lo = mid + 1
        return lo

    return {
        "accuracy": fit_accuracy(run),
        "min_interval_ms": minimum,
        "min_fix": quality,
        "speed_alpha": alpha,
        "peak_tau_s": tau,
        "first_fail_ms": first_transition(True),
        "first_pass_ms": first_transition(False),
    }


def predicted_packets(
    rows,
    start,
    model,
    accuracy_tree=None,
    geometry_model=None,
    alignment=None,
    *,
    unaided=False,
):
    last = start
    bad = stamp = height = spd = pos = vert = scale = vv = lpf = peak = 0
    spass = ipass = good = check = passed = failed = 0
    fifo = deque(maxlen=4)
    delayed = (0,) * (7 if geometry_model is not None else 2)
    for r in rows:
        if alignment is not None:
            alignment.external(r)
        now, horizon, msg = map(int, r[:3])
        dt = (msg - last) % MOD
        if r[6] != 3 and dt >= model["min_interval_ms"]:
            bad = r[3] < model["min_fix"]
            if not bad:
                last = msg
                stamp = max((msg - int(F(1000) * F(r[4])) - 5) % MOD, horizon)
                config = model["accuracy"]
                alpha = min(float(F(config["rate_per_ms"]) * F(dt)), 1.0)
                previous = np.array([spd, pos, vert])
                reported = r[[11, 13, 15]].astype(np.float32).astype(float)
                lows = (
                    np.asarray(config["floor_scales"], dtype=np.float32)
                    * r[config["floor_inputs"]].astype(np.float32)
                ).astype(float)
                if accuracy_tree is None:
                    values = [
                        accuracy_value(config["rule"], prev, raw, alpha, lo, hi)
                        for prev, raw, lo, hi in zip(
                            previous, reported, lows, config["caps"]
                        )
                    ]
                else:
                    args = np.column_stack((previous, reported, np.full(3, 1 - alpha)))
                    values = np.clip(
                        evaluate_expression(accuracy_tree, args, {}),
                        lows,
                        config["caps"],
                    )
                spd, pos, vert = np.where(r[[10, 12, 14]], values, 0.0)
                scale = 2
                is_unaided = unaided() if callable(unaided) else unaided
                if not is_unaided:
                    if r[9] >= 6:
                        scale = 1
                    elif r[9] == 5:
                        scale = float(F(1.4))
                vv = bool(r[8] and r[6] == 0)
                elapsed = (now - (check or now)) % MOD
                check = now
                a = model["speed_alpha"]
                lpf = np.clip(
                    a * (float(F(r[11])) if r[10] else 0) + (1 - a) * lpf, 0, 10
                )
                peak = max(
                    lpf,
                    (1 - min(float(F(elapsed) * F(0.001)) / model["peak_tau_s"], 1))
                    * peak,
                )
                if peak > 1.5:
                    spass = False
                elif peak < 1:
                    spass = True
                if not failed:
                    failed = passed = now
                if r[18] < 1 and r[19] < 1:
                    passed = now
                else:
                    failed = now
                if (now - passed) % MOD >= model["first_fail_ms"]:
                    ipass = False
                elif (now - failed) % MOD >= model["first_pass_ms"]:
                    ipass = True
                good = bool(spass and ipass)
                origin = r[21:23]
                origin_alt, reference, valid = 2000, 20.25, True
                if alignment is not None:
                    alignment.accept(r, spd, vert, delayed)
                    lane = alignment.lane
                    origin, origin_alt, reference, valid = (
                        lane.origin[:2],
                        lane.origin[2],
                        lane.ref,
                        lane.valid,
                    )
                if valid:
                    height = (
                        float(F(0.01 * int(r[5]) - reference))
                        if not r[7]
                        else 0.01 * (int(r[5]) - origin_alt)
                    )
                    packet = (stamp, height)
                    if geometry_model is not None:
                        packet += (
                            *r[25:28].astype(np.float32).astype(float),
                            *gps_geometry.project_location(
                                [*origin, *r[23:25]], geometry_model
                            ),
                        )
                    fifo.append(packet)
        ready = False
        while r[20] and fifo:
            age = (horizon - fifo[0][0]) % MOD
            if age >= MOD // 2:
                break
            packet = fifo.popleft()
            if age < 100:
                delayed = packet
                ready = True
        yield np.array(
            [
                last,
                bad,
                stamp,
                height,
                spd,
                pos,
                vert,
                scale,
                vv,
                lpf,
                peak,
                spass,
                ipass,
                good,
                check,
                passed,
                failed,
                ready,
                *delayed,
                *(alignment.outputs() if alignment is not None else ()),
            ]
        )


def predict(rows, start, model, accuracy_tree=None):
    return np.asarray(list(predicted_packets(rows, start, model, accuracy_tree)))


def stream(rng, n, start):
    t = start + np.cumsum(rng.choice([20, 69, 70, 71, 100, 250, 1000], n))
    msg = np.maximum.accumulate(np.where(rng.random(n) < 0.75, t, start))
    r = np.zeros((n, 21))
    r[:, 0:3] = np.column_stack(
        (t % MOD, (t - rng.integers(0, 220, n)) % MOD, msg % MOD)
    )
    r[:, 3] = rng.integers(2, 7, n)
    r[:, 4] = rng.uniform(0, 0.35, n)
    r[:, 5] = rng.integers(-300, 4000, n)
    r[:, 6] = rng.integers(0, 4, n)
    r[:, 7:9] = rng.integers(0, 2, (n, 2))
    r[:, 9] = rng.integers(3, 10, n)
    r[:, [10, 12, 14, 20]] = rng.random((n, 4)) < 0.8
    r[:, 11] = rng.uniform(0, 0.8, n) * np.where((np.arange(n) // 64) % 2, 30, 1)
    r[:, 13] = rng.uniform(0, 150, n)
    r[:, 15] = rng.uniform(0, 120, n)
    r[:, 16:18] = rng.uniform(0.2, 2, (n, 2))
    r[:, 18:20] = rng.uniform(0, 0.9, (n, 2))
    r[100:130, 18] = 1
    return r


def evaluate(run, model):
    rng = np.random.default_rng(5203)
    worst = np.zeros(20)
    failures = good = recalls = wrong = 0
    first = example = None
    for i in range(32):
        start = MOD - 1500 if i % 2 else 10000
        rows = stream(rng, 256, start)
        truth = run(rows, start)
        got = predict(rows, start, model)
        error = np.abs(truth - got)
        worst = np.maximum(worst, error.max(axis=0))
        bad = np.flatnonzero(
            np.any(error > ATOL, axis=1)
            | np.any(truth[:, EXACT] != got[:, EXACT], axis=1)
        )
        failures += len(bad)
        if len(bad) and first is None:
            j = int(bad[0])
            first = {
                "episode": i,
                "frame": j,
                "truth": truth[j].tolist(),
                "fitted": got[j].tolist(),
            }
        if example is None:
            indices = np.flatnonzero((truth[:, 13] == 1) & (truth[:, 17] == 1))
            if len(indices):
                j = int(indices[0])
                example = {
                    "episode": i,
                    "frame": j,
                    "raw_inputs": rows[j].tolist(),
                    "native": truth[j].tolist(),
                    "fitted": got[j].tolist(),
                }
        good += int(truth[:, 13].sum())
        recalls += int(truth[:, 17].sum())
        wrong += int(np.sum((rows[:, 3] >= 3) != truth[:, 13]))
    return {
        "frames": 8192,
        "failed_frames": failures,
        "first_failure": first,
        "max_error": worst.tolist(),
        "example": example,
        "quality_good_frames": good,
        "gps_recalls": recalls,
        "fix_only_quality_errors": wrong,
    }


def receiver_episode(rng, clocks):
    """Prime independent receivers with healthy numerical fixes before fast replay."""
    first = int(clocks[0])
    start = (first - 15500) % MOD
    warm = probe((first - np.arange(15000, 0, -250)) % MOD)
    warm[:, 5] = 2000
    warm[:, 9] = 8
    warm[:, 11] = 0.25
    warm[:, 20] = 1
    r = stream(rng, len(clocks), first)
    r[:, 5] = rng.integers(1700, 2350, len(clocks))
    receiver_fields = [2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15]
    latest = warm[-1, receiver_fields].copy()
    for i, clock in enumerate(clocks):
        if rng.random() < 0.09:
            latest = r[i, receiver_fields].copy()
            latest[0] = clock
        r[i, 0] = clock
        r[i, receiver_fields] = latest
    r[:, 18:20] = 0  # Height-only observations, no horizontal innovation input.
    r[:, 20] = 1
    return start, warm, r


def selector_inputs(arrivals, timeline, episode, reader):
    start, warm, raw = episode
    frames = np.flatnonzero(timeline[:, 0])
    current = raw[frames].copy()
    current[:, 1] = timeline[frames, 23]
    outputs = reader(np.concatenate((warm, current)), start)[len(warm) :]
    result = arrivals.copy()
    result[frames, 5] = outputs[:, 0]
    result[frames, 6] = 1  # Established origin.
    result[frames, 7] = outputs[:, 13]
    result[frames, 8] = outputs[:, 17]
    result[frames, 9] = outputs[:, 19]
    result[frames, 10] = outputs[:, 6]
    result[frames, 11] = current[:, 17]
    result[frames, 18] = outputs[:, 8]
    return result, outputs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    run, q, g = oracle(args.source, args.inventory, args.out)
    path = args.out / "model.json"
    if not args.replay:
        path.write_text(json.dumps(fit(run), indent=2) + "\n")
    result = {
        "revision": SOURCE_REV,
        "quality_member": q,
        "gps_member": g,
        "seed": 5203,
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
