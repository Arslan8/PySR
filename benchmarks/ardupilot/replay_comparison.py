"""Compare frozen predictions against native full-filter outputs on numeric Replay input."""

import argparse
import json
from pathlib import Path

import attitude_readiness
import baro_arrivals
import bootstrap
import covariance_prediction
import imu_handoff
import initial_covariance
import mag_arrivals
import mag_heading
import mixed_fusion
import native_replay
import numpy as np
import output_observer
import strapdown
import yaw_fusion
from cold_receiver import frozen
from replay_gps import GroundGPS

from pysr.recursive.expressions import Node, evaluate
from pysr.recursive.harmonic import RoundedPhaseModel


def pressure_rows(trace, times, begin):
    last = (1000, 0.0)
    for i, packet in enumerate(trace):
        # DAL records arrive on the caller clock, which keeps advancing
        # independently of the EKF's fusion horizon during initialization.
        j = i if i < begin else i - 1
        timestamp = 1000 + j * 10
        if timestamp in times:
            last = (timestamp, times[timestamp])
        yield (
            *last,
            packet[22],
            60,
            10,
            False,
            False,
            0.0,
            i >= begin and bool(packet[1]),
        )


def replay_covariance():
    base = frozen("061", "noise.json")["model"]
    # Same fitted variance laws with the estimator's configured noise amplitudes.
    old = np.float32(
        [0.015] * 3
        + [0.4] * 3
        + [1.0] * 3
        + [0.0001] * 3
        + [0.003] * 3
        + [0.01]
        + [0.002] * 6
        + [0.1] * 2
    ).astype(float)
    new = np.float32(
        [0.03] * 3
        + [0.6] * 3
        + [1.0] * 3
        + [0.0001] * 3
        + [0.0005] * 3
        + [0.005]
        + [0.001] * 3
        + [0.0001] * 3
        + [0.1] * 2
    ).astype(float)
    setting = {**base, "diagonal": np.asarray(base["diagonal"]) * (new / old) ** 2}
    return covariance_prediction.predictor(
        covariance_prediction.calibrated_noise(
            frozen("057", "covariance.json"), setting
        )
    )


def compass_packets(trace, fields, begin):
    readings = dict(fields)
    last = None
    rows = []
    for i, packet in enumerate(trace):
        stamp = 1000000 + (i if i < begin else i - 1) * 10000
        if stamp in readings:
            last = (stamp, readings[stamp])
        rows.append(
            [
                last[0],
                packet[13],
                packet[22],
                60,
                10,
                1,
                1,
                1,
                1,
                *last[1],
                0,
                0,
                0,
                i >= begin and bool(packet[1]),
            ]
        )
    return mag_arrivals.predict(
        np.array(rows), 5, 0, frozen("059", "reader.json")["model"]
    )


def rollout(
    increments, *, held_startup_clock, pressure, yaw_updates, compass=(), gps=False, gps_inputs=(), diagnostics=None
):
    n = len(increments)
    raw = np.zeros((n, 27))
    raw[:, :6] = increments
    raw[:, 6:9] = 0.01
    raw[:, 10] = 1000 + np.arange(n) * 10
    raw[:, 14:17] = 1
    # First DAL filtered accelerometer reading from zero filter memory.
    dt = np.float32(0.01)
    rc = np.float32(1) / (np.float32(2 * np.pi) * np.float32(20.0))
    raw[:, 18:21] = increments[0, 3:].astype(np.float32) / dt * (dt / (dt + rc))
    model = frozen("048")
    boot = frozen("062", "startup.json")
    init = bootstrap.predict(
        raw,
        26,
        boot["fits"][2:],
        boot["cutoff"],
        frozen("062", "history.json")["slots"],
        model,
    )
    calls = np.flatnonzero(init[:, 0])
    if not len(calls):
        return (
            np.broadcast_to(np.r_[init[0, 6:10], np.zeros(5)], (n, 9))
            .astype(np.float32)
            .astype(float),
            None,
            [],
        )
    t = int(calls[0])
    # The public UpdateFilter trigger invokes InitialiseFilter until ready, then
    # calls UpdateFilter on that same frame, reading the current IMU again.
    tail = raw[t:].copy()
    tail[:, 9] = 1
    prefix = raw[: t + 1].copy()
    if held_startup_clock:
        prefix[:, 10] = prefix[0, 10]
    stream = np.vstack((prefix, tail))
    full = imu_handoff.predict(stream, 26, model, held_clock=False)
    timeline = full[t + 1 :]
    heights = (
        list(
            baro_arrivals.packets(
                pressure_rows(full, dict(pressure), t + 1),
                5,
                1000,
                frozen("050"),
            )
        )
        if pressure
        else []
    )
    cov_step = replay_covariance()
    cov, _ = initial_covariance.predict(
        np.array([0.3, 0.5, 1.0, 3.0, float(dt)]), frozen("060", "init.json")["model"]
    )
    if compass:
        packets = compass_packets(full, compass, t + 1)
        tree_heading = Node.unpack(frozen("058", "search.json")["reports"][-1]["tree"])

        def heading(features):
            return evaluate(tree_heading, features[None], {})[0]

        order = frozen("058", "history.json")["selected"]
        product = mag_heading.learned_product()
        mag_memory = np.zeros(23)
        mag_memory[18] = 1
    h_rate = 0.0
    yaw = yaw_fusion.Correction(frozen("060", "yaw.json")["innovation_limit"])
    yaw_state = np.array([0.0, 0.0, 0.0, 0.0, 1000.0])
    attitude = frozen("057", "attitude.json")
    tree = Node.unpack(attitude["reports"][-1]["tree"])
    ar = np.zeros(14)
    ar[0] = 1
    yaw_frames = []
    correction = mixed_fusion.MixedCorrection()
    wiring = frozen("044", "wiring.json")
    state = np.zeros(28)
    state[12:15] = 1
    state[24:] = init[t, 6:10]
    aux = np.zeros(28)
    buf = init[t, 6:].reshape(28, 10).copy()
    memory = np.zeros(21)
    propagate = strapdown.predictor(frozen("046"))
    observe = output_observer.predictor(frozen("047"))
    earth = RoundedPhaseModel.unpack(frozen("059", "earth.json")["model"])(
        np.array([350000000])
    )[0]
    y = np.zeros((n, 9))
    y[:, :4] = state[24:]
    receiver = GroundGPS(gps_inputs) if gps_inputs else None
    horizontal = np.zeros((n, 2))
    for i, trace in enumerate(timeline, start=t):
        p = trace[14:23]
        avg = trace[4]
        ar[4] = full[i, 20]
        a = attitude_readiness.predicted(ar[None], attitude["logic"], tree)[0]
        ar[[0, 5, 7, 8]] = a[:4]
        if receiver:
            receiver.control(i, full[i, 22], full[i, 4], ar[5], compass and mag_memory[5], state, cov, buf)
        absolute = bool(receiver and receiver.absolute)
        bias = np.r_[state[9:12], state[15]]
        if trace[1]:
            state, aux = propagate(
                state, aux, np.r_[p[:8], earth, state[9:12], state[15], avg], absolute
            )
            if heights or compass:
                cov, h_rate = cov_step(
                    np.r_[state[24:], p[:7], state[9:16], state[5], avg], cov, h_rate
                )
                if not absolute:
                    cov[12:15, :] = cov[:, 12:15] = 0
                cov[16:, :] = cov[:, 16:] = 0
                if compass and packets[i + 1, 9]:
                    field = packets[i + 1, 10:13]
                    now = trace[13]
                    if not mag_memory[5]:
                        r = np.zeros(18)
                        r[:4] = [*field, 0.1]
                        r[11:18] = [0.05, state[8], 0, now, 0, 1, state[8]]
                        q, cov, mag_memory = mag_heading.predict(
                            r,
                            np.vstack([state[24:], buf[:, :4]]),
                            cov,
                            mag_memory,
                            heading,
                            product,
                            order,
                        )
                        state[24:], buf[:, :4] = q[0], q[1:]
                        state[16:19] = mag_memory[:3]
                    if mag_memory[5]:
                        r = np.r_[
                            field,
                            float(np.float32(0.1)),
                            0.5,
                            300,
                            now,
                            0,
                            int(not absolute),
                            aux[[2, 5]],
                        ]
                        state, cov, yaw_state = yaw.step(state, cov, r, yaw_state)
                        yaw_frames.append(i)
                if (
                    not compass
                    and yaw_updates
                    and ar[5]
                    and trace[13] - yaw_state[4] > 140
                ):
                    heading = np.r_[np.zeros(4), 0.5, 300, trace[13], 0, 1, aux[[2, 5]]]
                    state, cov, yaw_state = yaw.step(
                        state, cov, heading, yaw_state, predicted_heading=True
                    )
                    yaw_frames.append(i)
                if receiver:
                    receiver.advance(int(trace[13]), int(p[8]))
                baro = bool(heights and heights[i + 1][3])
                fix = bool(absolute and receiver.ready)
                if baro or fix:
                    z = np.zeros(6)
                    if baro:
                        z[5] = -heights[i + 1][5]
                    if fix:
                        _, z[:3], z[3:5] = receiver.delayed
                    flags = (4 if baro else 0) | (11 if fix else 0)
                    if not absolute:
                        flags |= 512 | 2
                    scale = receiver.scale if receiver else (2.0 if gps else 1.0)
                    state, cov, diagnostic = correction.predict(
                        state, cov, z, np.array([float(np.float32(0.3)), 1.0, 9.0, scale, aux[20], avg]),
                        flags | 96, wiring, horizontal_speed_floor=float(np.float32(0.3)))
                    if flags & 3:
                        ar[1:4] = diagnostic[25:28]
        obs = np.r_[trace[5:13], np.zeros(3), bias, dt, 2.0, 25.0, avg]
        now = int(trace[13])
        buf, memory = observe(
            state,
            obs,
            buf,
            memory,
            int(trace[2]),
            int(trace[3]),
            now,
            (now - int(p[8])) % 2**32,
            bool(trace[1]),
        )
        if receiver:
            horizontal[i] = buf[0, 7:9] if absolute else receiver.horizontal
        y[i] = np.r_[buf[0, :7], buf[0, 9], memory[1]]
    if diagnostics is not None:
        diagnostics.update(entry=receiver.entry if receiver else None, horizontal=horizontal.astype(np.float32))
    return y.astype(np.float32).astype(float), t, yaw_frames


def compare(
    raw,
    ref,
    *,
    held_startup_clock,
    pressure=(),
    yaw_updates=True,
    compass=(),
    gps=False, gps_inputs=(), diagnostics=None,
):
    q = [r for r in ref["records"] if r["mavpackettype"] == "NKQ"]
    nav = [r for r in ref["records"] if r["mavpackettype"] == "NKF1"]
    times = [1000000 + i * 10000 for i in range(len(raw))]
    for records in (q, nav):
        if [r["TimeUS"] for r in records] != times or any(
            r["C"] != 100 for r in records
        ):
            raise ValueError("missing or duplicate native frame/core")
    fields = ["Q1", "Q2", "Q3", "Q4", "VN", "VE", "VD", "PD", "dPD"]
    expected = np.array(
        [[a[k] if k in a else b[k] for k in fields] for a, b in zip(q, nav)]
    )
    got, t, yaw_frames = rollout(
        raw,
        held_startup_clock=held_startup_clock,
        pressure=pressure,
        yaw_updates=yaw_updates,
        compass=compass,
        gps=gps, gps_inputs=gps_inputs, diagnostics=diagnostics,
    )
    errors = abs(expected - got)
    wrong = errors.max(axis=1) > 1e-7
    changing = np.flatnonzero(np.any(expected != expected[0], axis=1))
    i = int(np.flatnonzero(wrong)[0]) if wrong.any() else None
    return {
        "seed": ref["seed"],
        "input_sha256": ref["raw_sha256"],
        "binary_sha256": ref["binary_sha256"],
        "frames": len(raw),
        "columns": fields,
        "model_first_update": t,
        "predicted_heading_updates": yaw_frames,
        "native_first_change": int(changing[0]) if len(changing) else None,
        "first_difference": None
        if i is None
        else {"frame": i, "native": expected[i].tolist(), "fitted": got[i].tolist()},
        "failures": int(wrong.sum()),
        "peak_by_channel": errors.max(axis=0).tolist(),
        "first_update": None
        if t is None
        else {
            "native": expected[t].tolist(),
            "fitted": got[t].tolist(),
            "peak": float(errors[t].max()),
        },
    }


def experiment(args):
    results = []
    for enabled in (False, True):
        for seed in range(args.seed, args.seed + args.episodes):
            raw, ref = native_replay.execute(
                args.source,
                args.out / f"baro-{int(enabled)}-{seed}",
                seed,
                args.frames,
                enabled,
            )
            r = compare(
                raw, ref, held_startup_clock=True, pressure=ref["pressure_inputs"]
            )
            if enabled:
                no_yaw = compare(
                    raw,
                    ref,
                    held_startup_clock=True,
                    pressure=ref["pressure_inputs"],
                    yaw_updates=False,
                )
                r["no_heading_updates_control"] = {
                    k: no_yaw[k]
                    for k in ("failures", "first_difference", "peak_by_channel")
                }
                omitted = compare(raw, ref, held_startup_clock=True)
                r["no_pressure_updates_control"] = {
                    k: omitted[k]
                    for k in ("failures", "first_difference", "peak_by_channel")
                }
            control = compare(
                raw, ref, held_startup_clock=False, pressure=ref["pressure_inputs"]
            )
            r["advancing_bootstrap_clock_control"] = {
                k: control[k]
                for k in ("failures", "first_difference", "peak_by_channel")
            }
            r["barometer"] = enabled
            print(
                seed,
                enabled,
                r["model_first_update"],
                r["native_first_change"],
                r["failures"],
                r["peak_by_channel"],
                flush=True,
            )
            results.append(r)
    (args.out / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=6330)
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--frames", type=int, default=128)
    experiment(p.parse_args())
