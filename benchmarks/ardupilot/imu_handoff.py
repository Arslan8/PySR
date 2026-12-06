"""Carry the native and fitted startup rings into subsequent propagation calls."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import bootstrap
import imu_schedule
import numpy as np
from cold_receiver import frozen


def oracle(source, inventory, out):
    bind, digest = imu_schedule.build_oracle(
        source, inventory, out, bootstrap=True, packet_handoff=True
    )
    ptr = np.ctypeslib.ndpointer(np.float64, ndim=2, flags="C_CONTIGUOUS")
    fn = bind("handoff", ct.c_bool, ptr, ct.c_uint, ct.c_uint, ptr)

    def observe(raw, depth):
        raw = np.ascontiguousarray(raw, dtype=float)
        if raw.ndim != 2 or raw.shape[1] != 27 or not 1 <= depth <= 255:
            raise ValueError("invalid handoff dimensions")
        y = np.empty((len(raw), 23 + 9 * depth))
        if not fn(raw, len(raw), depth, y):
            raise MemoryError("IMU buffer")
        return y

    return observe, digest


def predict(raw, depth, model, *, clear_history=False, held_clock=True):
    s = imu_schedule.predict(
        raw[:, :18],
        depth,
        model,
        startup_history=not clear_history,
        hold_startup_clock=held_clock,
    )
    ready = s[:, 5].copy()
    ready[:1] = 0
    return np.column_stack((ready, s[:, [0, 2, 3, 4]], s[:, 6:24], s[:, 52:]))


def timeline(prefix, times, acceleration, rng, calls_per_update, native, model):
    """Align fresh raw arrivals to the navigation clock and retain the ready packet."""
    prefix = prefix.copy()
    prefix[:, 10] = (prefix[:, 10] - prefix[-1, 10] + int(times[0]) - 10) % 2**32
    ticks = len(times) * calls_per_update
    dt = 0.01 / calls_per_update
    tail = np.broadcast_to(prefix[-1], (ticks, 27)).copy()
    tail[:, :6] = rng.normal(0, 0.0001 / calls_per_update, (ticks, 6))
    tail[:, 3:6] += acceleration * dt
    tail[:, 6:9] = dt
    tail[:, 9] = 0
    tail[calls_per_update - 1 :: calls_per_update, 9] = 1
    offsets = 10 - np.arange(1, calls_per_update + 1) * round(dt * 1000)
    tail[:, 10] = (times[:, None] - offsets).ravel() % 2**32
    stream = np.vstack((prefix, tail))
    traces = [
        a[len(prefix) - 1 :] for a in (native(stream, 4), predict(stream, 4, model))
    ]
    for a in traces:
        if np.any(a[:, 0] != 1) or not np.array_equal(a[1:, 1], tail[:, 9]):
            raise ValueError("observed cadence differs from navigation input schedule")
    return traces


def advance_output(step, x, buf, mem, packet, period, bias=None):
    if bias is None:
        bias = np.r_[x[9:12], x[15]]
    u = np.r_[
        packet[5:13], np.zeros(3), bias, float(np.float32(period)), 1.0, 25.0, packet[4]
    ]
    now = int(packet[13])
    delay = (now - int(packet[22])) % 2**32
    return step(
        x, u, buf, mem, int(packet[2]), int(packet[3]), now, delay, bool(packet[1])
    )


def assess(source, inventory, out):
    observe, digest = oracle(source, inventory, out)
    model = frozen("048")
    rng = np.random.default_rng(6301)
    cases = []
    for ep in range(48):
        depth = [1, 4, 13, 26][ep % 4]
        raw = bootstrap.stream(rng, 192)
        a = observe(raw, depth)
        b = predict(raw, depth, model)
        control = predict(raw, depth, model, clear_history=True)
        advancing = predict(raw, depth, model, held_clock=False)
        err = np.max(abs(a - b), axis=1)
        exact = [0, 1, 2, 3, 13, 22, *range(31, a.shape[1], 9)]
        bad = (err > 1e-9) | np.any(a[:, exact] != b[:, exact], axis=1)
        t = int(np.flatnonzero(a[:, 0])[0])
        j = t + 1 + int(np.flatnonzero(a[t + 1 :, 1])[0])
        cases.append(
            {
                "depth": depth,
                "first_ready": t,
                "first_prediction": j,
                "first_age_ms": int((a[j, 13] - a[j, 22]) % 2**32),
                "wrong_frames": int(bad.sum()),
                "peak": float(err.max()),
                "advancing_clock_wrong_frames": int(
                    np.any(np.abs(a - advancing) > 1e-9, axis=1).sum()
                ),
                "empty_history_wrong_frames": int(
                    np.any(np.abs(a - control) > 1e-9, axis=1).sum()
                ),
            }
        )
    report = {"wrapper": digest, "seed": 6301, "cases": cases}
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    if any(c["wrong_frames"] for c in cases):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    assess(args.source, args.inventory, args.out)
