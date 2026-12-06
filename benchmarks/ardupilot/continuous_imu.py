"""Replay a single raw IMU stream through the bounded delayed EKF and output observer."""

import argparse
import json
from pathlib import Path

import baro_arrivals
import cold_receiver
import covariance_prediction as cov
import gps_alignment
import gps_arrivals
import gps_geometry
import gps_mixed
import height_selection
import imu_schedule
import mixed_fusion
import numpy as np
import output_observer
import strapdown
from height_gate_attitude import CHECKS
from run import SOURCE_REV

from pysr.recursive.expressions import Node

ATOL = 1e-9


def frozen(checkpoint, file="model.json"):
    return json.loads((CHECKS / checkpoint / file).read_text())


def trajectory(
    initial,
    inputs,
    schedule,
    prop,
    covariance,
    fuse,
    observer,
    *,
    newest=False,
    selector=None,
):
    x, s, p, b, t = (v.copy() for v in initial)
    rows, earth_rate, measurements, noise, fuse_mode = inputs
    height = 0.0
    u = rows.copy()
    state = []
    outputs = []
    diagnostics = []
    increments = []

    def set_bias(i):
        u[i, 11:18] = np.r_[x[9:12], x[12:15], x[15]]

    set_bias(0)

    def consume(i, trace):
        nonlocal x, s, p, b, t, height
        row = u[i]
        avg = trace[4]
        raw = trace[6:15]
        packet = trace[15:24]
        vel_bias = np.r_[row[11:14], row[17]]
        d = np.zeros(28)
        err = np.zeros(6)
        if trace[0]:
            if newest:
                packet = trace[52:].reshape(4, 9)[int(trace[2])]
            omega = (
                selector.origins[-1][6:9]
                if isinstance(selector, gps_mixed.MixedSelector) and selector.cold
                else earth_rate
            )
            args = np.r_[packet[:8], omega, vel_bias, avg]
            x, s = prop(x, s, args, True)
            err = s[22:28] - trace[37:43]
            covariance_input = np.r_[x[24:], packet[:7], x[9:16], x[5], avg]
            p, height = covariance(covariance_input, p, height)
            z, variance, mode = measurements[i], noise[i].copy(), int(fuse_mode[i])
            if isinstance(selector, gps_mixed.MixedSelector):
                z, variance, mode = selector.measurement(
                    i, packet, x[8], s[:9], b[0, 9]
                )
            elif selector is not None:
                z, variance[2], mode = selector(i, packet[8], x[8])
            x, p, d = fuse(x, p, z, np.r_[variance, s[20], avg], mode)
            if isinstance(selector, gps_mixed.MixedSelector):
                selector.feedback(d, mode)
        now = int(raw[8])
        delay = (now - int(packet[8])) % 2**32
        current = np.r_[
            raw[:8],
            np.zeros(3),
            vel_bias,
            float(np.float32(row[8])),
            1.0,
            25.0,
            avg,
        ]
        b, t = observer(
            x,
            current,
            b,
            t,
            int(trace[2]),
            int(trace[3]),
            now,
            delay,
            bool(trace[0]),
        )
        state.append(np.r_[x, s, p.ravel(), height])
        outputs.append(np.r_[b.ravel(), t])
        diagnostics.append(d)
        increments.append(err)
        if i + 1 < len(u):
            set_bias(i + 1)

    timeline = schedule(u, 4, consume)
    return [np.array(v) for v in (timeline, state, outputs, diagnostics, increments)]


def baro_inputs(timeline, reader, events, start_stamp, inputs):
    rows, earth_rate, _, noise, _ = inputs
    n = len(rows)
    update = timeline[:, 0].astype(bool)
    frames = np.flatnonzero(update)
    arrivals = np.zeros((len(frames), 9))
    arrivals[:, :2] = np.asarray(events)[frames]
    arrivals[:, 2] = timeline[frames, 23]
    arrivals[:, 3:5] = [20, 10]
    arrivals[:, 8] = 1
    packets = reader(arrivals, 4, start_stamp)
    modes = np.zeros(n, dtype=int)
    modes[frames] = 4 * packets[:, 3].astype(int)
    z = np.zeros((n, 6))
    z[frames, 5] = -packets[:, 5]
    return (rows, earth_rate, z, noise, modes), packets


def evaluate(
    source,
    inventory,
    out,
    *,
    barometer=False,
    selection=False,
    learned_noise=False,
    gps=False,
    symbolic_gps=False,
    spatial=False,
    cold=False,
):
    imu, h1 = imu_schedule.oracle(source, inventory, out / "imu", feedback=True)
    prop, h2 = strapdown.oracle(source, inventory, out / "strapdown", dynamic_dt=True)
    covariance, h3 = cov.oracle(source, inventory, out / "covariance", dynamic_dt=True)
    fuse, h4 = mixed_fusion.oracle(
        source,
        inventory,
        out / "fusion",
        motion=True,
        dynamic_dt=True,
        receiver_modes=spatial,
    )
    observer, h5 = output_observer.oracle(
        source, inventory, out / "observer", dynamic_dt=True
    )
    imu_schedule_model = frozen("048")

    def schedule(u, d, after):
        return imu_schedule.predict(u, d, imu_schedule_model, after)

    correction = mixed_fusion.MixedCorrection()
    wiring = frozen("044", "wiring.json")
    fit_stages = (
        schedule,
        strapdown.predictor(frozen("046")),
        cov.predictor(frozen("045")),
        lambda x, p, z, r, f: correction.predict(x, p, z, r, f, wiring),
        output_observer.predictor(frozen("047")),
    )
    if gps:
        if cold:
            gps_read, quality_hash, gps_hash = gps_alignment.oracle(
                source, inventory, out / "gps", cold=True
            )
            alignment_model = frozen("054")
            origin_errors = warm_count = before_origin = live_origins = 0
            origin_example = None
        else:
            gps_read, quality_hash, gps_hash = gps_arrivals.oracle(
                source, inventory, out / "gps", spatial=spatial
            )
        gps_model = frozen("052")
        accuracy_tree = (
            Node.unpack(
                frozen("052", "search-refined.json")["reports"][-1]["expanded_tree"]
            )
            if symbolic_gps
            else None
        )
        gps_errors = recalls = quality_good = 0
        if spatial:
            geometry_model = frozen("053")
            geometry_native, antenna_hash = gps_geometry.oracle(
                source, inventory, out / "geometry"
            )
            geometry_fit = gps_geometry.predictor(geometry_model)
            geometry_max = 0.0
            innovation_feedback = 0
            spatial_example = None
            velocity_dimensions = np.zeros(2, int)
    if barometer:
        native_baro, baro_hash = baro_arrivals.oracle(source, inventory, out / "baro")
        baro_model = frozen("050")
        packet_errors = requested = 0
    if selection:
        select_run, select_hash = height_selection.oracle(
            source, inventory, out / "selection"
        )
        select_model, baro_model = frozen("051"), frozen("050")
        variance_tree = (
            Node.unpack(frozen("051", "variance-tree.json")) if learned_noise else None
        )
        selection_failures = 0
        source_requests = np.zeros((2, 2), int)
    example = None
    control_frames = control_failures = 0
    control_max = 0.0
    seed = 5103 if learned_noise else 5102 if selection else 5002 if barometer else 4900
    if gps:
        seed = 5404 if cold else 5304 if spatial else 5208 if symbolic_gps else 5204
    rng = np.random.default_rng(seed)
    worst = np.zeros(6)
    first = None
    failed = updates = forced = 0
    masks = np.zeros(8, int)
    for episode in range(32):
        n = 256
        rows = imu_schedule.stream(rng, n)
        # Keep IMU intervals physically consistent with this fast input stream.
        rows[:, 6:8] = rows[:, 8:9] * rng.uniform(0.95, 1.05, (n, 2))
        fuse_mode = rng.integers(0, 32, n)
        measurements = rng.normal(0, 4, (n, 6))
        noise = np.column_stack((rng.uniform(0.1, 4, (n, 3)), rng.uniform(1, 2, n)))
        earth_rate = rng.uniform(-7e-5, 7e-5, 3)
        start, aux = strapdown.initial(rng)
        start[9:12] = rng.uniform(-0.001, 0.001, 3)
        start[15] = rng.uniform(-0.005, 0.005)
        aux[:9] = strapdown.qbasis(start[24:]) @ frozen("046")["matrix"]
        _, _, buf, mem = output_observer.generate(rng)
        a = rng.normal(size=(24, 24))
        prior = a @ a.T / 24
        scale = np.minimum(
            0.2, np.sqrt(0.1 * np.asarray(correction.caps) / prior.diagonal())
        )
        prior *= np.outer(scale, scale)

        initial = (start, aux, prior, buf, mem)
        inputs = (rows, earth_rate, measurements, noise, fuse_mode)
        native_inputs = fitted_inputs = wrong_inputs = inputs
        if barometer:
            # Schedule depends on IMU timing. Check the preliminary schedule
            # against each side's actual closed-loop trajectory below.
            ref_times = imu(rows.copy(), 4, lambda *_: None)
            fit_times = schedule(rows.copy(), 4, lambda *_: None)
            latest = int(rows[0, 10])
            altitude = 0.0
            events = []
            for row in rows:
                if rng.random() < 0.13:
                    latest, altitude = int(row[10]), rng.normal(0, 2)
                events.append((latest, altitude))
            start_stamp = (int(rows[0, 10]) - 100) % 2**32

            context = events, start_stamp, inputs
            native_inputs, ref_packets = baro_inputs(ref_times, native_baro, *context)
            fitted_inputs, fit_packets = baro_inputs(
                fit_times,
                lambda *args: baro_arrivals.predict(*args, baro_model),
                *context,
            )
            requested += int(ref_packets[:, 3].sum())
            packet_errors += int(np.any(ref_packets != fit_packets, axis=1).sum())
            if episode < 4:
                wrong_inputs, _ = baro_inputs(
                    fit_times,
                    lambda *args: baro_arrivals.predict(*args, baro_model, newest=True),
                    *context,
                )
        native_select = fit_select = wrong_select = None
        if selection:
            arrivals = height_selection.coupled_inputs(rng, rows[:, 10])
            native_arrivals = fitted_arrivals = control_arrivals = arrivals
            if gps and not spatial:
                receiver = gps_arrivals.receiver_episode(rng, rows[:, 10])
                ref_times = imu(rows.copy(), 4, lambda *_: None)
                fit_times = schedule(rows.copy(), 4, lambda *_: None)
                native_arrivals, ref_gps = gps_arrivals.selector_inputs(
                    arrivals, ref_times, receiver, gps_read
                )
                fitted_arrivals, fit_gps = gps_arrivals.selector_inputs(
                    arrivals,
                    fit_times,
                    receiver,
                    lambda u, s: gps_arrivals.predict(u, s, gps_model, accuracy_tree),
                )
                control_arrivals = fitted_arrivals.copy()
                control_arrivals[:, 7] = receiver[2][:, 3] >= 3
                gps_errors += int(np.any(ref_gps != fit_gps, axis=1).sum())
                recalls += int(ref_gps[:, 17].sum())
                quality_good += int(ref_gps[:, 13].sum())
            native_select = height_selection.CoupledSelector(
                native_arrivals.copy(), select_run
            )
            fit_select = height_selection.CoupledSelector(
                fitted_arrivals.copy(),
                lambda *args: height_selection.predict(
                    *args, select_model, baro_model, variance_tree=variance_tree
                ),
            )
            wrong_select = height_selection.CoupledSelector(
                control_arrivals.copy(),
                lambda *args: height_selection.predict(
                    *args,
                    select_model,
                    baro_model,
                    forget=not gps,
                    variance_tree=variance_tree,
                ),
            )
            if spatial:
                data = gps_mixed.episode(rng, rows[:, 10])
                models = (gps_model, accuracy_tree, geometry_model)
                control_models = models
                if cold:
                    data = cold_receiver.prepare_navigation(data, episode, rng)
                    control_models = (
                        *models,
                        cold_receiver.Acquisition(
                            alignment_model, geometry_model, ignore_wait=True
                        ),
                    )
                    models = (
                        *models,
                        cold_receiver.Acquisition(alignment_model, geometry_model),
                    )
                native_select = gps_mixed.MixedSelector(
                    data, native_select, geometry_native, reader=gps_read
                )
                fit_select = gps_mixed.MixedSelector(
                    data, fit_select, geometry_fit, models=models
                )
                wrong_select = gps_mixed.MixedSelector(
                    data,
                    wrong_select,
                    geometry_fit,
                    models=control_models,
                    ignore_offset=not cold,
                )
        native = trajectory(
            initial,
            native_inputs,
            imu,
            prop,
            covariance,
            fuse,
            observer,
            selector=native_select,
        )
        fitted = trajectory(initial, fitted_inputs, *fit_stages, selector=fit_select)
        if selection:
            left, right = (
                np.asarray(native_select.outputs),
                np.asarray(fit_select.outputs),
            )
            selection_failures += int(np.any(np.abs(left - right) > ATOL, axis=1).sum())
            np.add.at(
                source_requests,
                ((left[:, 0] == 2).astype(int), left[:, 6].astype(int)),
                1,
            )
        if spatial:
            a, b = np.array(native_select.log), np.array(fit_select.log)
            errs = np.max(np.abs(a - b), axis=1)
            exact = [*gps_arrivals.EXACT, -1]
            gps_errors += int(
                np.sum((errs > ATOL) | np.any(a[:, exact] != b[:, exact], axis=1))
            )
            if cold:
                ao, bo = np.array(native_select.origins), np.array(fit_select.origins)
                warm_count += len(ao) - len(a)
                origin_errors += int(np.any(np.abs(ao - bo) > ATOL, axis=1).sum())
                before_origin += int(np.sum(ao[:, 0] == 0))
                transitions = np.flatnonzero(np.diff(ao[:, 0], prepend=0))
                live_origins += int(np.sum(transitions >= len(ao) - len(a)))
                if origin_example is None and len(transitions):
                    j = int(transitions[0])
                    origin_example = {
                        "episode": episode,
                        "reader_step": j,
                        "native": ao[j].tolist(),
                        "fitted": bo[j].tolist(),
                    }
            modes = a[:, -1].astype(int)
            velocity_updates = (modes & 1) != 0
            np.add.at(
                velocity_dimensions,
                ((modes[velocity_updates] & 128) == 0).astype(int),
                1,
            )
            usable = np.flatnonzero((a[:, 17] == 1) & velocity_updates)
            if spatial_example is None and len(usable):
                j = int(usable[0])
                spatial_example = {
                    "episode": episode,
                    "scheduled_update": j,
                    "delayed_stamp": int(a[j, 18]),
                    "delayed_velocity_ne_position": a[j, 20:25].tolist(),
                    "native_corrected_velocity_ne_down": a[j, 25:31].tolist(),
                    "fitted_corrected_velocity_ne_down": b[j, 25:31].tolist(),
                    "previous_velocity_position_innovation_ratios": a[
                        j, -3:-1
                    ].tolist(),
                }
            geometry_max = max(geometry_max, float(errs.max()))
            recalls += int(a[:, 17].sum())
            quality_good += int(a[:, 13].sum())
            innovation_feedback += int(np.any(a[:, -3:-1] != 0, axis=1).sum())
        if barometer or (gps and not spatial):
            for pre, actual in ((ref_times, native[0]), (fit_times, fitted[0])):
                if not np.array_equal(pre[:, [0, 23]], actual[:, [0, 23]]):
                    raise RuntimeError("feedback changed barometer request timing")
        if episode < 4:
            wrong = trajectory(
                initial,
                wrong_inputs,
                *fit_stages,
                newest=not (selection or barometer),
                selector=wrong_select,
            )
            errors = np.max(np.abs(native[2][:, :10] - wrong[2][:, :10]), axis=1)
            control_frames += len(errors)
            control_failures += int(np.sum(errors > ATOL))
            control_max = max(control_max, float(errors.max()))
        for i in range(n):
            a, sa, oa, da, ca = (v[i] for v in native)
            b, sb, ob, db, cb = (v[i] for v in fitted)
            err = [
                np.max(np.abs(a - b)),
                np.max(np.abs(sa - sb)),
                np.max(np.abs(oa[:10] - ob[:10])),
                np.max(np.abs(oa[10:] - ob[10:])),
                np.max(np.abs(da - db)),
                max(np.max(np.abs(ca)), np.max(np.abs(cb))),
            ]
            worst = np.maximum(worst, err)
            exact = np.array_equal(
                a[[0, 1, 2, 3, 5, 14, 23, 32, 43]], b[[0, 1, 2, 3, 5, 14, 23, 32, 43]]
            ) and np.array_equal(da[15:25], db[15:25])
            if a[0] and a[23] and example is None:
                example = {
                    "episode": episode,
                    "frame": i,
                    "now_ms": int(a[14]),
                    "delayed_ms": int(a[23]),
                    "native_quat_velocity_position": oa[:10].tolist(),
                    "fitted_quat_velocity_position": ob[:10].tolist(),
                }
            if a[0]:
                updates += 1
                forced += int(not rows[i, 9])
                masks[int(da[15]) + 2 * int(da[16]) + 4 * int(da[17])] += 1
            if not exact or not np.all(np.array(err) <= ATOL):
                failed += 1
                if first is None:
                    first = {"episode": episode, "frame": i, "errors": err}
    return {
        "revision": SOURCE_REV,
        "native_hashes": [h1, h2, h3, h4, h5],
        "seed": seed,
        **(
            {
                "receiver_warmup_calls": warm_count,
                "uninitialized_receiver_steps": before_origin,
                "origins_set_during_navigation": live_origins,
                "origin_failures": origin_errors,
                "origin_example": origin_example,
            }
            if cold
            else {}
        ),
        **(
            {
                "antenna_sha256": antenna_hash,
                "observation_example": spatial_example,
                "two_three_component_velocity_tests": velocity_dimensions.tolist(),
                "max_receiver_geometry_feedback_error": geometry_max,
                "nonzero_innovation_feedback_updates": innovation_feedback,
            }
            if spatial
            else {}
        ),
        **(
            {
                "gps_projection_sha256": gps_hash,
                "quality_sha256": quality_hash,
                "receiver_mismatches": gps_errors,
                "quality_good": quality_good,
                "gps_recalls": recalls,
            }
            if gps
            else {}
        ),
        **(
            {
                "selection_member_sha256": select_hash,
                "selection_failures": selection_failures,
                "baro_gps_by_skip_fuse": source_requests.tolist(),
            }
            if selection
            else {}
        ),
        **(
            {
                "barometer_member_sha256": baro_hash,
                "height_requests": requested,
                "packet_mismatches": packet_errors,
            }
            if barometer
            else {}
        ),
        "episodes": 32,
        "frames": 8192,
        "filter_updates": updates,
        "example": example,
        (
            "no_wait_origin_control"
            if cold
            else "ignore_antenna_control"
            if spatial
            else "fix_only_control"
            if gps
            else "memoryless_source_control"
            if selection
            else "newest_packet_control"
        ): {
            "frames": control_frames,
            "current_output_failures": control_failures,
            "max_abs_current_output": control_max,
        },
        "forced_updates": forced,
        "group_masks": masks.tolist(),
        "absolute_tolerance": ATOL,
        "failed_frames": failed,
        "first_failure": first,
        "max_abs_imu_delayed_state_current_output_observer_memory_fusion_increment_consistency": worst.tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["source", "inventory", "out"]:
        p.add_argument(key, type=Path)
    p.add_argument("--replay", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--barometer", action="store_true")
    mode.add_argument("--height-selection", action="store_true")
    mode.add_argument("--learned-height-noise", action="store_true")
    mode.add_argument("--gps-arrivals", action="store_true")
    mode.add_argument("--symbolic-gps", action="store_true")
    mode.add_argument("--spatial-gps", action="store_true")
    mode.add_argument("--acquire-origin", action="store_true")
    args = p.parse_args()
    spatial = args.spatial_gps or args.acquire_origin
    gps = args.gps_arrivals or args.symbolic_gps or spatial
    result = evaluate(
        args.source,
        args.inventory,
        args.out,
        barometer=args.barometer,
        selection=args.height_selection or args.learned_height_noise or gps,
        learned_noise=args.learned_height_noise or gps,
        gps=gps,
        symbolic_gps=args.symbolic_gps or spatial,
        spatial=spatial,
        cold=args.acquire_origin,
    )
    path = args.out / "results.json"
    if args.replay:
        if result != json.loads(path.read_text()):
            raise RuntimeError("replay differs")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if (
        result["failed_frames"]
        or result.get("packet_mismatches")
        or result.get("selection_failures")
        or result.get("receiver_mismatches")
        or result.get("origin_failures")
    ):
        raise SystemExit(1)
