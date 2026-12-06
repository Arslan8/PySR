"""GPS dropout and return with independent receiver, fusion clocks and navigation states."""

import argparse
import json
from pathlib import Path

import aiding_cycles
import aiding_reset
import attitude_readiness
import bootstrap
import cold_receiver
import covariance_prediction
import gps_alignment
import ground_observations
import height_selection
import imu_handoff
import initial_covariance
import mag_arrivals
import mag_heading
import numpy as np
import position_selector
import post_reset
import receiver_reset
import yaw_fusion

from pysr.recursive.expressions import Node


def episode(rng, ep, n):
    epoch = 2**32 - 3700 if ep % 2 else 310000
    now = (epoch + np.arange(n) * 10) % 2**32
    rows = np.zeros((n, 39))
    rows[:, 0] = now
    rows[:, 1] = (now - 40) % 2**32
    rows[:, 2] = (epoch + (np.arange(n) // 8) * 80) % 2**32
    rows[:, [4, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 28, 29, 30, 31]] = [
        0.06,
        12500,
        1,
        9,
        1,
        0.45,
        1,
        0.6,
        1,
        0.9,
        0.5,
        0.5,
        1,
        90,
        255,
        100,
        6,
    ]
    origin = rng.integers(-500000000, 500000000, 2)
    for j in range(0, n, 8):
        phase = j % 192
        rows[j : j + 8, 3] = 1 if 64 <= phase < 152 else 3
        rows[j : j + 8, 23:25] = origin + rng.integers(-15, 16, 2)
        rows[j : j + 8, 25:28] = rng.normal(0, 0.1, 3)
        if phase in (32, 48):
            rows[j : j + 8, 25] += 8
        if phase in (40, 48):
            rows[j : j + 8, 23] += 1500
    return (epoch - 500) % 2**32, rows


def experiment(args):
    native_receiver, _, _ = gps_alignment.oracle(
        args.source, args.inventory, args.out / "gps", cold=True
    )
    reference_receiver = None
    if args.reference_stage == "receiver":
        reference_receiver, _, _ = gps_alignment.oracle(
            args.source, args.inventory, args.out / "diagnostic_gps", cold=True
        )
    run, verify_bias, hashes = aiding_reset.oracle(
        args.source, args.inventory, args.out / "controller"
    )
    machinery = post_reset.Replay(args.source, args.inventory, args.out / "navigation")
    if args.reference_stage in ("propagation", "fusion", "observer"):
        stages = list(machinery.fitted)
        index = {"propagation": 1, "fusion": 3, "observer": 4}[args.reference_stage]
        stages[index] = machinery.native[index]
        machinery.fitted = tuple(stages)
    noise_setting = (
        cold_receiver.frozen("061", "noise.json")["model"]
        if args.default_gyro_noise
        else None
    )
    cov_native, _ = covariance_prediction.oracle(
        args.source,
        args.inventory,
        args.out / "mode_covariance",
        dynamic_dt=True,
        dynamic_mode=True,
        gyro_noise=noise_setting["gyro_noise"] if noise_setting else None,
    )
    # Intervene on a dense prior, then identify directions cleared only when unaided.
    sample_rng = np.random.default_rng(5715)
    u0 = np.r_[covariance_prediction.context(sample_rng), 0.01, 1.0]
    prior = np.eye(24) * 1e-4 + np.ones((24, 24)) * 1e-5
    probe, _ = cov_native(u0, prior, 0)
    cleared = np.flatnonzero(np.all(probe == 0, axis=1) & np.all(probe == 0, axis=0))
    u0[-1] = 0
    active, _ = cov_native(u0, prior, 0)
    if not np.all(active.diagonal()[cleared] > 0):
        raise ValueError("unexcited covariance directions")
    noise_model = cold_receiver.frozen("057", "covariance.json")
    if args.imu_handoff and noise_setting:
        noise_model = covariance_prediction.calibrated_noise(noise_model, noise_setting)
    cov_fitted = covariance_prediction.predictor(
        noise_model,
        fixed_noise=None if args.imu_handoff else noise_setting,
        growth_guard=(
            cold_receiver.frozen("061", "guard.json")["model"]
            if args.ground_frames and not args.omit_growth_guard
            else None
        ),
    )
    model = aiding_cycles.Controller(cold_receiver.frozen("057"))
    geom = cold_receiver.frozen("053")
    native_align, _ = attitude_readiness.oracle(
        args.source, args.inventory, args.out / "tilt"
    )
    fit_alignment = cold_receiver.frozen("057", "attitude.json")
    tree = Node.unpack(fit_alignment["reports"][-1]["tree"])
    aligners = [
        native_align,
        lambda rows: attitude_readiness.predicted(rows, fit_alignment["logic"], tree),
    ]
    magnetic = (
        mag_heading.NavigationHeading(
            args.source, args.inventory, args.out / "magnetic"
        )
        if args.magnetic_heading or args.compass_arrivals
        else None
    )
    if args.compass_arrivals:
        read_compass, _ = mag_arrivals.oracle(
            args.source, args.inventory, args.out / "compass_reader"
        )
        compass_model = cold_receiver.frozen("059", "reader.json")["model"]
    if args.yaw_fusion:
        native_yaw, _ = yaw_fusion.oracle(
            args.source, args.inventory, args.out / "yaw_fusion"
        )
        correction = yaw_fusion.Correction(
            cold_receiver.frozen("060", "yaw.json")["innovation_limit"]
        )
        yaw_steps = (native_yaw, correction.step)
    yaw_counts = np.zeros((2, 2), int)
    yaw_peak = 0.0
    yaw_examples = {}
    if args.initial_covariance:
        init_native, _ = yaw_fusion.oracle(
            args.source,
            args.inventory,
            args.out / "initial_covariance",
            initialization=True,
        )
        init_model = cold_receiver.frozen("060", "init.json")["model"]
    harmonic = None
    if args.rounded_phase:
        from pysr.recursive.harmonic import RoundedPhaseModel

        harmonic = RoundedPhaseModel.unpack(
            cold_receiver.frozen("059", "earth.json")["model"]
        )
    bias_qualified = [0, 0]
    min_worst_bias_var = [float("inf"), float("inf")]
    compass_mismatches = compass_recalls = 0
    seed = args.seed
    rng = np.random.default_rng(seed)
    ground_frames = args.ground_frames
    n = 384 + ground_frames
    baro_updates = np.zeros(2, int)
    baro_error = 0.0
    qualification = []
    if ground_frames:
        selector, _ = position_selector.oracle(
            args.source, args.inventory, args.out / "selector"
        )
        routing = position_selector.with_hold_expression(
            cold_receiver.frozen("061", "selector.json")["model"],
            Node.unpack(
                cold_receiver.frozen("061", "hold.json")["reports"][-1]["tree"]
            ),
        )
        barometer, _ = height_selection.oracle(
            args.source, args.inventory, args.out / "barometer"
        )
    handoff_events = []
    if args.imu_handoff:
        read_handoff, _ = imu_handoff.oracle(
            args.source, args.inventory, args.out / "imu_handoff"
        )
    startup_events = []
    if args.bootstrap:
        start_native, _ = bootstrap.oracle(
            args.source, args.inventory, args.out / "bootstrap"
        )
        startup_model = cold_receiver.frozen("062", "startup.json")
        startup_slots = cold_receiver.frozen("062", "history.json")["slots"]
        imu_model = cold_receiver.frozen("048", "model.json")
    worst = np.zeros(7)
    alignment_error = 0.0
    if args.reference_stage == "heading":
        magnetic.fitted = magnetic.native
    first_tilt = []
    yaw_responses = []
    bad = acquired = rejected = passed = wrong = 0
    counts = np.zeros((3, 3), int)
    first = None
    example = []
    histories = []
    for ep in range(args.episodes):
        start, rows = episode(rng, ep, n)
        yaw_memory = np.zeros((2, 5))
        qualified_at = [None, None]
        previous_observation = np.zeros((2, 6))
        if ground_frames:
            ground_rng = np.random.default_rng([seed, ep, 61])
            rows[:ground_frames, 3] = 3
            rows[:ground_frames, 23:25] = rows[0, 23:25]
            rows[:ground_frames, 25:28] = 0.0
        # Matched quiet warmup from the production initial error of one.
        alignment = np.zeros((2, 14))
        alignment[:, 0] = 1.0
        alignment[:, 4] = 0.01
        alignment[:, 9:12] = [1, 0, 1]
        alignment[:, 12] = ep % 3
        if magnetic:
            alignment[:, 9:12] = 1
        if not args.aligned_start and not args.cold_readers:
            for k, step in enumerate(aligners):
                for _ in range(506):
                    a = step(alignment[k : k + 1])[0]
                    alignment[k, [0, 5, 7, 8]] = a[:4]
        tilt_at = yaw_at = None
        base, p = machinery.prepare(rng)
        # Positive semidefinite covariance with already calibrated gyro biases.
        scale = np.ones(24)
        scale[9:12] = 1e-6
        p = p * np.outer(scale, scale)
        r, g, _, _, d, h = aiding_cycles.sample(rng, ep)
        d[14] = 1
        d[17:19] = [0, 1]
        d[aiding_cycles.CLOCKS] = (start - 10000) % 2**32
        h[:3] = 1
        h[9:11] = [0.01, 1]
        h[13:16] = [260, 450, 550]
        if magnetic:
            rows[:, 31] = 2 + 8
        native_rows = rows.copy()
        fitted_rows = rows.copy()
        x, aux, buf, mem = base
        if ground_frames:
            # Start level and stationary. Origin and filter attitude are distinct:
            # the receiver must still qualify while EKF tilt and yaw align.
            x[:] = 0
            x[12:15] = 1
            x[24] = 1
            aux[:] = 0
            aux[:9] = np.eye(3).ravel()
            buf[:] = 0
            buf[:, 0] = 1
            mem[:] = 0
            d[19:21] = 0
        states = [
            [
                x.copy(),
                aux.copy(),
                buf.copy(),
                mem.copy(),
                p.copy(),
                d.copy(),
                0.0,
                start,
            ]
            for _ in range(2)
        ]
        if args.bootstrap:
            startup_rng = np.random.default_rng([seed, ep, 62])
            raw = bootstrap.stream(startup_rng, 96)
            acceleration = np.r_[startup_rng.uniform(-0.7, 0.7, 2), -9.8]
            acceleration *= 9.8 / np.linalg.norm(acceleration)
            raw[:, 18:21] = acceleration
            raw[:, 21:27] = 0  # numerical velocity/position reset results on the ground
            raw[:, 14:17] = 1
            raw[:, 11:14] = raw[:, 17:18] = 0
            raw[:, :3] = 0
            raw[:, 3:6] = raw[:, 7:8] * acceleration
            ref = start_native(raw, 4)
            got = bootstrap.predict(
                raw,
                4,
                startup_model["fits"][2:],
                startup_model["cutoff"],
                startup_slots,
                imu_model,
            )
            first_ready = []
            for lane, history in enumerate((ref, got)):
                calls = np.flatnonzero(history[:, 0])
                if not len(calls):
                    raise ValueError("startup never ready")
                t = int(calls[0])
                first_ready.append(t)
                current, aux_, buf_, mem_ = states[lane][:4]
                row = history[t]
                buf_[:] = row[6:].reshape(buf_.shape)
                current[24:] = buf_[0, :4]
                current[3:9] = buf_[0, 4:]
                aux_[:9] = (
                    post_reset.strapdown.qbasis(current[24:]) @ machinery.attitude
                )
                mem_[1:3] = row[[5, 4]]
            startup_events.append(
                {
                    "episode": ep,
                    "first_ready": first_ready,
                    "acceleration": acceleration.tolist(),
                    "max_error": float(np.max(np.abs(ref - got))),
                    "quaternion": ref[first_ready[0], 6:10].tolist(),
                }
            )
        if args.imu_handoff:
            if first_ready[0] != first_ready[1]:
                raise ValueError("startup lanes diverged before handoff")
            traces = imu_handoff.timeline(
                raw[: first_ready[0] + 1],
                rows[:, 0],
                acceleration,
                np.random.default_rng([seed, ep, 63]),
                2 if args.fast_imu else 1,
                read_handoff,
                imu_model,
            )
            prior_packets = [trace[0] for trace in traces]
            raw_tail = [trace[1:] for trace in traces]
            packets = [a[a[:, 1].astype(bool)] for a in raw_tail]
            horizons = [a[:, 22] for a in packets]
            native_rows[:, 1], fitted_rows[:, 1] = horizons
            handoff_events.append(
                {
                    "episode": ep,
                    "first_delayed_packet": packets[0][0, 14:23].tolist(),
                    "first_current_packet": packets[0][0, 5:14].tolist(),
                    "raw_calls": len(raw_tail[0]),
                    "observer_only_calls": len(raw_tail[0]) - n,
                    "first_indices": packets[0][0, 2:4].tolist(),
                    "max_packet_difference": float(
                        np.max(np.abs(raw_tail[0] - raw_tail[1]))
                    ),
                    "different_horizons": int(
                        np.count_nonzero(horizons[0] != horizons[1])
                    ),
                }
            )
        if ground_frames:
            height_packets = ground_observations.packets(
                barometer,
                rows[:, 0],
                ground_rng,
                horizons if args.imu_handoff else None,
            )
            baro_error = max(
                baro_error, float(np.max(np.abs(height_packets[0] - height_packets[1])))
            )
        if args.initial_covariance:
            # Vary configured noise independently without perturbing the arrival generator.
            config = np.r_[
                np.random.default_rng([seed, ep, 60]).uniform(0.2, 2.0, 4), 0.01
            ]
            states[0][4], _ = init_native(config, p, 0.0)
            states[1][4], _ = initial_covariance.predict(config, init_model)
        all_fitted = fitted_rows
        if magnetic:
            magnetic.start(states[0][0], ep)
            if args.bootstrap:
                magnetic.memory[1][14:18] = magnetic.memory[1][18:22] = states[1][0][
                    24:
                ]
            if args.compass_arrivals:
                arrivals, initial_stamp = mag_arrivals.generate(
                    rows[:, 0].astype(np.int64), ep, seed, challenge=False
                )
                if args.yaw_fusion:
                    # Fixed offsets and compass yaw selection isolate the aligned
                    # single-sensor branch; individual updates can still be unhealthy.
                    arrivals[:, 7] = 1
                    arrivals[:, 12:15] = arrivals[0, 12:15]
                if ground_frames:
                    arrivals[:, 9:12] = np.array(
                        [300.0, 0.0, 200.0]
                    ) + ground_rng.normal(0, 4, (n, 3))
                if args.yaw_gate_challenge:
                    # Inject an isolated magnetic reversal after the stationary prefix.
                    arrivals[ground_frames + 96 : ground_frames + 120, 9:11] *= -1
                capacity = 1 + ep % 8
                if args.imu_handoff:
                    arrivals[:, 2] = horizons[0]
                native_packets = read_compass(arrivals, capacity, initial_stamp)
                if args.imu_handoff:
                    arrivals[:, 2] = horizons[1]
                fitted_packets = mag_arrivals.predict(
                    arrivals, capacity, initial_stamp, compass_model
                )
                compass_mismatches += int(
                    np.any(native_packets != fitted_packets, axis=1).sum()
                )
                compass_recalls += int(native_packets[:, 9].sum())
        if magnetic and not args.cold_readers:
            warm = np.repeat(rows[:1], 64, axis=0)
            warm[:, 0:3] = ((int(rows[0, 0]) - np.arange(64, 0, -1) * 250) % 2**32)[
                :, None
            ]
            warm[:, 25:28] = 0
            start = (int(warm[0, 0]) - 250) % 2**32
            native_receiver(warm, start, latest=True, unaided=True)
            if reference_receiver:
                reference_receiver(warm, start, latest=True, unaided=True)
            all_fitted = np.vstack((warm, fitted_rows))
            fitted_rows = all_fitted[len(warm) :]
        fitted = receiver_reset.fitted_reader(
            all_fitted,
            start,
            geom,
            harmonic=harmonic,
            unaided=lambda states=states: states[1][5][14] != 0,
        )
        if magnetic and not args.cold_readers:
            for _ in warm:
                next(fitted)
        successes = 0
        events = []
        gyro_blocked_after_loss = 0
        increments = rng.normal(0, 0.0001, (n, 6))
        if args.bootstrap:
            increments[:, 3:6] += acceleration * 0.01
        else:
            increments[:, 5] -= 0.098
        for j in range(n):
            saved = []
            observer_trace = []
            for k, (control, stages) in enumerate(
                (
                    (run, machinery.native),
                    (
                        run if args.reference_stage == "controller" else model.step,
                        machinery.fitted,
                    ),
                )
            ):
                x, aux, buf, mem, p, d, height, last = states[k]
                if args.imu_handoff:
                    prev = packets[k][j - 1] if j else prior_packets[k]
                    if args.fast_imu:
                        fast = raw_tail[k][2 * j]
                        buf, mem = imu_handoff.advance_output(
                            stages[4], x, buf, mem, fast, 0.005
                        )
                        prev = fast
                    alignment[k, 4] = prev[20]
                row = (native_rows if k == 0 else fitted_rows)[j]
                row[18:20] = d[22:24]
                row[35:37] = [x[8], buf[0, 9]]
                mode = int(d[14])
                now = int(row[0])
                reader = native_receiver if k == 0 else reference_receiver
                if reader:
                    rx = reader(
                        row[None, :],
                        start,
                        reset=j == 0 and (not magnetic or args.cold_readers),
                        latest=True,
                        unaided=mode != 0,
                    )[0]
                else:
                    rx = next(fitted)
                if last != rx[0] and rx[25]:
                    d[18] = 0
                gate = h.copy()
                if args.imu_handoff:
                    gate[9] = prev[4]
                if not args.aligned_start:
                    ar = alignment[k]
                    # An external heading service acknowledges the previous reset request.
                    if not magnetic and j >= 33 and (ar[7] or ar[8]):
                        ar[6] = 1
                        if k == 0 and yaw_at is None:
                            yaw_at = j
                        ar[7:9] = 0
                    alignment_result = aligners[k](ar[None, :])[0]
                    ar[[0, 5, 7, 8]] = alignment_result[:4]
                    gate[1:3] = ar[5:7]
                    gate[10] = alignment_result[4]
                    if k == 0 and ar[5] and tilt_at is None:
                        tilt_at = j
                gate[3:5] = rx[[34, 17]]
                gate[5] = row[6]
                gate[17:19] = (now - 2000) % 2**32
                if ground_frames:
                    gate[19] = height_packets[k][j - 1, 3] if j else 0.0
                else:
                    gate[19] = 2 + 0.002 * j
                rr, gg = receiver_reset.measurements(r, g, row, rx)
                rr[1] = mode
                gg[8:14] = 0
                gg[19:] = aux[:9]
                s = np.vstack((x[3:9], buf[:, 4:]))
                if args.initial_covariance:
                    max_bias_var = float(np.max(p.diagonal()[9:12]))
                    if ground_frames and qualified_at[k] is None:
                        inputs = (
                            p.diagonal()[9:12],
                            gg[19:].reshape(3, 3),
                            gate[9],
                            gate[10],
                        )
                        ready = (
                            verify_bias(*inputs)
                            if k == 0
                            else aiding_reset.learned_bias(model.reset, *inputs)
                        )
                        if ready:
                            qualified_at[k] = j
                    min_worst_bias_var[k] = min(min_worst_bias_var[k], max_bias_var)
                s, p, d = control(rr, gg, s, p, d, gate)
                if args.initial_covariance:
                    bias_qualified[k] += bool(d[15])
                x[3:9] = s[0]
                buf[:, 4:] = s[1:]
                if magnetic:
                    if args.compass_arrivals:
                        packet = (native_packets if k == 0 else fitted_packets)[j]
                        ready = bool(packet[9] and arrivals[j, 7] and not packet[3])
                        if ready and not args.yaw_fusion:
                            p = magnetic.step(
                                k, j, ep, ar, x, buf, p, now, packet=packet
                            )
                    else:
                        p = magnetic.step(k, j, ep, ar, x, buf, p, now)
                    if k == 0 and ar[6] and yaw_at is None:
                        yaw_at = j
                mode = int(d[14])
                if (
                    k == 0
                    and successes
                    and mode == 1
                    and rx[25]
                    and rx[17]
                    and rx[34]
                    and gate[1]
                    and gate[2]
                    and not d[15]
                ):
                    gyro_blocked_after_loss += 1
                if args.imu_handoff:
                    packet_row = packets[k][j]
                    delayed = packet_row[14:22]
                    if args.newest_imu and k == 1:
                        young = int(packet_row[2])
                        delayed = packet_row[23:].reshape(4, 9)[young, :8]
                    avg = packet_row[4]
                else:
                    delayed = np.r_[increments[j], 0.01, 0.01]
                    avg = 0.01
                u = np.r_[delayed, rx[31:34], x[9:12], x[15], avg]
                x, aux = stages[1](x, aux, u, mode != 1)
                cov_input = np.r_[x[24:], u[:7], x[9:16], x[5], avg]
                if k == 0 or args.reference_stage == "covariance":
                    p, height = cov_native(np.r_[cov_input, mode], p, height)
                else:
                    p, height = cov_fitted(cov_input, p, height)
                    if mode == 1:
                        p[cleared, :] = 0
                        p[:, cleared] = 0
                if args.yaw_fusion and ready:
                    p = magnetic.step(k, j, ep, ar, x, buf, p, now, packet=packet)
                    if k == 0 and ar[6] and yaw_at is None:
                        yaw_at = j
                    if ar[6] and magnetic.memory[k][6]:
                        # The reset uses the configured table on odd episodes.
                        decl = (
                            -magnetic.dec if ep % 2 else float(np.float32(magnetic.dec))
                        )
                        yaw_input = np.r_[
                            packet[10:13],
                            decl,
                            0.35,
                            300,
                            now,
                            int(
                                not ground_frames
                                or (args.yaw_gate_challenge and j >= ground_frames)
                            ),
                            mode,
                            aux[[2, 5]],
                        ]
                        updated_x, updated_p, yaw_memory[k] = yaw_steps[k](
                            x, p, yaw_input, yaw_memory[k]
                        )
                        if k == 0 or not args.omit_yaw_posterior:
                            x, p = updated_x, updated_p
                        applied = int(yaw_memory[k, 4] == now)
                        yaw_counts[k, applied] += 1
                        if (
                            k == 0
                            and str(applied) not in yaw_examples
                            and abs(yaw_memory[k, 0]) > 0.01
                        ):
                            yaw_examples[str(applied)] = {
                                "episode": ep,
                                "frame": j,
                                "innovation": yaw_memory[k, 0],
                                "ratio": yaw_memory[k, 1],
                            }
                diagnostic = np.zeros(28)
                baro_ready = bool(ground_frames and height_packets[k][j, 6])
                if ground_frames:
                    hh = height_packets[k][j]
                    request = [
                        mode,
                        rx[17],
                        baro_ready,
                        0,
                        0,
                        0.005 if args.fast_imu else 0.01,
                        row[6],
                    ]
                    source_values = np.r_[
                        previous_observation[k], rx[20:25], d[19:21], hh[8]
                    ]
                    selected = (
                        selector(request, source_values)
                        if k == 0
                        else position_selector.predict(request, source_values, routing)
                    )
                    previous_observation[k] = selected[2:8]
                    flags = int(selected[0])
                    if mode == 1 and args.omit_ground_position:
                        flags &= ~2
                    z = selected[2:8].copy()
                else:
                    flags = 3 if mode == 0 and rx[17] else 0
                    z = np.r_[rx[20:25], -rx[19]]
                if flags:
                    variance = height_packets[k][j, 9] if baro_ready else 1.0
                    if mode == 1:
                        flags |= 512
                        baro_updates[k] += 1
                    elif flags & 1:
                        flags |= 8
                    x, p, diagnostic = stages[3](
                        x,
                        p,
                        z,
                        np.array([rx[4], rx[5], variance, rx[7], aux[20], avg]),
                        flags,
                    )
                    if ground_frames:
                        if flags & 1:
                            d[22] = diagnostic[12]
                        if flags & 2:
                            d[23] = diagnostic[13]
                        if np.any(diagnostic[15:17]):
                            alignment[k, 1:4] = diagnostic[25:28]
                    else:
                        d[22:24] = diagnostic[12:14]
                        alignment[k, 1:4] = diagnostic[25:28]
                    accepted = diagnostic[15:17].astype(bool)
                    d[np.array([8, 9])[accepted]] = now
                    if k == 0 and mode == 0 and rx[17]:
                        passed += int(accepted.sum())
                        rejected += int((~accepted).sum())
                previous_down_integral = mem[11]
                if args.imu_handoff:
                    buf, mem = imu_handoff.advance_output(
                        stages[4],
                        x,
                        buf,
                        mem,
                        packet_row,
                        0.005 if args.fast_imu else 0.01,
                        bias=u[11:15],
                    )
                else:
                    obs = np.r_[u[:8], np.zeros(3), u[11:15], 0.01, 1.0, 25.0, 0.01]
                    buf, mem = stages[4](
                        x, obs, buf, mem, j % 4, (j + 1) % 4, now, 30, True
                    )
                if magnetic:
                    observer_trace.append(
                        {
                            "previous_integral": float(previous_down_integral),
                            "state_down": float(x[8]),
                            "delayed_down": float(buf[1, 9]),
                            "updated_integral": float(mem[11]),
                        }
                    )
                states[k] = [x, aux, buf, mem, p, d, height, rx[0]]
                saved.append([rx[:37], x, p, buf, mem, d, diagnostic])
            ref, got = saved
            ae = np.max(np.abs(alignment[0] - alignment[1]))
            if args.yaw_fusion:
                ye = np.max(np.abs(yaw_memory[0] - yaw_memory[1]))
                yaw_peak = max(yaw_peak, ye)
                if ye > 1e-9 and first is None:
                    first = {
                        "episode": ep,
                        "step": j,
                        "yaw_native": yaw_memory[0].tolist(),
                        "yaw_fitted": yaw_memory[1].tolist(),
                    }
            alignment_error = max(alignment_error, ae)
            err = np.array([np.max(np.abs(a - b)) for a, b in zip(ref, got)])
            worst = np.maximum(worst, err)
            if not (
                ae <= 1e-9
                and np.all(err <= 1e-9)
                and (not args.yaw_fusion or ye <= 1e-9)
            ):
                bad += 1
                if first is None:
                    first = {
                        "episode": ep,
                        "step": j,
                        "errors": err.tolist(),
                        "columns": [
                            int(np.argmax(abs(a - b))) for a, b in zip(ref, got)
                        ],
                    }
                    if magnetic:
                        first["down_position_integral"] = dict(
                            zip(("native", "fitted"), observer_trace)
                        )
            old, new = map(int, ref[5][[16, 14]])
            counts[old, new] += 1
            wrong += int((0 if rows[j, 3] >= 3 else 1) != new)
            if old != new:
                successes += int(new == 0)
                events.append([j, old, new])
                if ep == 0:
                    example.append(
                        {
                            "step": j,
                            "old": old,
                            "new": new,
                            "native": ref[1][3:9].tolist(),
                            "fitted": got[1][3:9].tolist(),
                        }
                    )
        qualification.append(qualified_at)
        histories.append(
            {
                "episode": ep,
                "transitions": events,
                "gyro_blocked_after_loss": gyro_blocked_after_loss,
            }
        )
        acquired += successes >= 2
        first_tilt.append(tilt_at)
        yaw_responses.append(yaw_at)
    report = {
        "controller_sha256": hashes["NavEKF2_core::setAidingMode()"],
        "seed": seed,
        "unaided_zero_directions": cleared.tolist(),
        "first_tilt_frames": first_tilt,
        "yaw_acknowledgment_frames": yaw_responses,
        "alignment_max_error": alignment_error,
        "episodes": args.episodes,
        "histories": histories,
        "frames": args.episodes * n,
        "failed_frames": bad,
        "first": first,
        "max_errors": worst.tolist(),
        "reacquired": acquired,
        "transition_counts": counts.tolist(),
        "accepted_channel_groups": passed,
        "rejected_channel_groups": rejected,
        "fix_only_wrong_frames": wrong,
        "example": example,
    }
    if magnetic:
        missing = sum(set(event) != {"native", "fitted"} for event in magnetic.events)
        largest = max(
            (
                np.max(
                    np.abs(
                        np.r_[
                            event["native"]["frame"],
                            event["native"]["delta_yaw"],
                            event["native"]["quaternion"],
                        ]
                        - np.r_[
                            event["fitted"]["frame"],
                            event["fitted"]["delta_yaw"],
                            event["fitted"]["quaternion"],
                        ]
                    )
                )
                for event in magnetic.events
                if set(event) == {"native", "fitted"}
            ),
            default=0.0,
        )
        report["magnetic_reset_pass"] = bool(
            len(magnetic.events) == args.episodes and not missing and largest <= 1e-9
        )
        report["max_reset_difference"] = largest
        report["magnetic_resets"] = magnetic.events
        report["yaw_reset_frames"] = report.pop("yaw_acknowledgment_frames")
    if args.compass_arrivals:
        report["reader_mismatch_frames"] = compass_mismatches
        report["reader_recalls"] = compass_recalls
    if args.yaw_fusion:
        report["yaw_fusion"] = {
            "counts_skipped_applied": yaw_counts.tolist(),
            "max_diagnostic_error": yaw_peak,
            "examples": yaw_examples,
        }
    if args.initial_covariance:
        report["started_from_covariance_init"] = True
        report["gyro_bias_qualified_frames"] = bias_qualified
        report["minimum_maximum_gyro_bias_variance"] = min_worst_bias_var
    if args.imu_handoff:
        report["imu_handoff"] = handoff_events
        report["newest_imu_control"] = args.newest_imu
    if args.yaw_gate_challenge:
        report["tail_inflight_yaw_gate_with_reversed_field"] = True
    if args.cold_readers:
        report["receiver_and_tilt_warmup_calls"] = 0
    if args.bootstrap:
        report["startup"] = startup_events
    if args.omit_growth_guard:
        report["omit_fitted_covariance_guard"] = True
    if args.omit_ground_position:
        report["both_lanes_omit_ground_position_control"] = True
    if noise_setting:
        report["gyro_bias_process_noise"] = noise_setting["gyro_noise"]
    if ground_frames:
        report["ground_alignment"] = {
            "frames_before_dropouts": ground_frames,
            "first_bias_threshold_frame": qualification,
            "unaided_baro_updates": baro_updates.tolist(),
            "max_baro_error": baro_error,
        }
    if args.omit_yaw_posterior:
        report["diagnostic_omit_fitted_yaw_posterior"] = True
    if args.rounded_phase:
        report["rounded_receiver_phase"] = True
    if args.reference_stage:
        report["diagnostic_native_stage_on_fitted_inputs"] = args.reference_stage
    dest = args.out / "results.json"
    if args.replay:
        if report != json.loads(dest.read_text()):
            raise ValueError("replay differs")
    else:
        dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if (
        bad
        or any(
            e["different_horizons"] or not (e["max_packet_difference"] <= 1e-9)
            for e in handoff_events
        )
        or any(not (e["max_error"] <= 1e-9) for e in startup_events)
        or (
            args.yaw_fusion
            and (np.any(yaw_counts == 0) or not np.array_equal(*yaw_counts))
        )
        or compass_mismatches
        or baro_error > 1e-9
        or acquired < min(args.episodes, 12)
        or not rejected
        or not report.get("magnetic_reset_pass", True)
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--bootstrap",
        action="store_true",
        help="Initialize from native and fitted accelerometer startup sequences",
    )
    p.add_argument(
        "--cold-readers",
        action="store_true",
        help="Skip the GPS and tilt warmup before bootstrap navigation",
    )
    p.add_argument(
        "--yaw-gate-challenge",
        action="store_true",
        help="Supply the yaw service in-flight gate and reverse the horizontal field briefly after ground startup",
    )
    p.add_argument(
        "--fast-imu",
        action="store_true",
        help="Two raw IMU and output-observer calls per navigation prediction",
    )
    p.add_argument("--imu-handoff", action="store_true")
    p.add_argument(
        "--newest-imu",
        action="store_true",
        help="Use the youngest IMU increment for fitted strapdown and covariance",
    )
    p.add_argument("--seed", type=int, default=5718)
    p.add_argument("--episodes", type=int, default=24)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--aligned-start", action="store_true")
    modes.add_argument("--magnetic-heading", action="store_true")
    p.add_argument("--replay", action="store_true")
    p.add_argument(
        "--omit-growth-guard",
        action="store_true",
        help="diagnostic omission of the fitted high-position-variance guard",
    )
    modes.add_argument("--compass-arrivals", action="store_true")
    p.add_argument(
        "--reference-stage",
        choices=[
            "propagation",
            "fusion",
            "observer",
            "heading",
            "controller",
            "receiver",
            "covariance",
        ],
        help="Diagnostic intervention on the fitted trajectory for error attribution",
    )
    p.add_argument(
        "--rounded-phase",
        action="store_true",
        help="use the validated mixed-precision receiver harmonic",
    )
    p.add_argument(
        "--yaw-fusion",
        action="store_true",
        help="apply repeated aligned Euler yaw corrections before GPS fusion",
    )
    p.add_argument(
        "--omit-yaw-posterior",
        action="store_true",
        help="diagnostic control discarding the fitted yaw state and covariance corrections",
    )
    p.add_argument(
        "--initial-covariance",
        action="store_true",
        help="initialize both covariances independently from numeric noise settings",
    )
    p.add_argument(
        "--ground-frames",
        type=int,
        default=0,
        help="additional stationary frames at 100 Hz with unaided barometer and position fusion",
    )
    p.add_argument(
        "--default-gyro-noise",
        action="store_true",
        help="use the pinned EKF2 gyro-bias process-noise default and calibrated 100 Hz noise matrix",
    )
    p.add_argument(
        "--omit-ground-position",
        action="store_true",
        help="control suppressing unaided horizontal observations on both trajectories",
    )
    args = p.parse_args()
    if args.imu_handoff and not (args.bootstrap and args.cold_readers):
        p.error("IMU handoff requires bootstrap with cold readers")
    if args.fast_imu and not args.imu_handoff:
        p.error("fast IMU requires a handoff")
    if args.newest_imu and not args.imu_handoff:
        p.error("newest IMU control requires a handoff")
    if args.yaw_gate_challenge and not (
        args.bootstrap and args.compass_arrivals and args.yaw_fusion
    ):
        p.error(
            "yaw gate challenge requires bootstrap, compass arrivals and yaw fusion"
        )
    if args.cold_readers and not args.bootstrap:
        p.error("cold readers requires a bootstrap trial")
    if args.bootstrap and not args.ground_frames:
        p.error("bootstrap requires a ground navigation trial")
    if args.omit_ground_position and not args.ground_frames:
        p.error("omission control requires a ground trial")
    if args.ground_frames and (
        args.ground_frames < 0
        or not (args.initial_covariance and args.yaw_fusion and args.rounded_phase)
    ):
        p.error(
            "ground alignment requires positive ground frames, initial covariance, yaw fusion and rounded phase"
        )
    if args.omit_yaw_posterior and not args.yaw_fusion:
        p.error("omitting yaw corrections requires --yaw-fusion")
    if args.yaw_fusion and not args.compass_arrivals:
        p.error("yaw fusion requires timestamped compass arrivals")
    if args.reference_stage == "heading" and not (
        args.magnetic_heading or args.compass_arrivals
    ):
        p.error("the heading intervention requires a magnetic navigation mode")
    experiment(args)
