"""Drive the complete native mode controller through the first GPS-aided reset."""

import argparse
import json
from pathlib import Path

import aiding_entry
import aiding_receiver
import aiding_reset
import aiding_symbolic
import cold_receiver
import gps_alignment
import gps_arrivals
import gps_geometry
import numpy as np
import post_reset

from pysr.recursive.expressions import Node, evaluate


def fitted_reader(raw, start, geom, *, unaided=True, harmonic=None):
    accuracy = Node.unpack(
        cold_receiver.frozen("052", "search-refined.json")["reports"][-1][
            "expanded_tree"
        ]
    )
    stream = gps_arrivals.predicted_packets(
        raw,
        start,
        cold_receiver.frozen("052"),
        accuracy,
        geom,
        cold_receiver.Acquisition(cold_receiver.frozen("054"), geom, harmonic=harmonic),
        unaided=unaided,
    )
    last = start
    vel = np.zeros(3)
    pos = np.zeros(2)
    for src, out in zip(raw, stream):
        if out[0] != last:
            last = out[0]
            vel = src[25:28].astype(np.float32).astype(float)
            if out[25]:
                pos = gps_geometry.project_location([*out[26:28], *src[23:25]], geom)
        yield np.r_[out, vel, pos]


def measurements(r, g, row, obs):
    r, g = r.copy(), g.copy()
    now = int(row[0])
    r[:8] = [
        now,
        1,
        obs[0],
        (now - 2000) % 2**32,
        (now - 2000) % 2**32,
        (now - 2000) % 2**32,
        row[1],
        obs[2],
    ]
    r[8:12] = [*row[16:18], *obs[4:6]]
    r[27:30] = [0, *obs[41:43]]
    g[4:7] = obs[38:41]
    return r, g


def experiment(args):
    reader, _, _ = gps_alignment.oracle(
        args.source, args.inventory, args.out / "receiver", cold=True
    )
    native, _, _ = aiding_reset.oracle(
        args.source, args.inventory, args.out / "controller"
    )
    replay = post_reset.Replay(args.source, args.inventory, args.out / "rollout")
    follow_rng = np.random.default_rng(5607)
    follow_worst = np.zeros(5)
    follow_bad = follow_updates = 0
    geom = cold_receiver.frozen("053")
    project = gps_geometry.predictor(geom)
    gates = cold_receiver.frozen("055")
    gps = Node.unpack(cold_receiver.frozen("055", "search.json")["reports"][-1]["tree"])
    reset = cold_receiver.frozen("056")
    expression = Node.unpack(cold_receiver.frozen("056", "search.json")[-1]["tree"])
    rng = np.random.default_rng(5604)
    worst = np.zeros(3)
    failures = tested = skipped = wrong_delayed = 0
    first = None
    records = []
    for ep in range(48):
        start, raw = cold_receiver.episode(rng, ep)
        if ep % 2 == 0:
            # Keep a clean moving receiver eligible while varying each message.
            j = np.arange(len(raw))
            raw[:, 3] = 3
            raw[:, 6] = 0
            raw[:, 29] = 1
            raw[:, 23] = np.clip(raw[0, 23] + 2 * j, -899999999, 899999999)
            raw[:, 24] = (raw[0, 24] + 4 * j + 1800000000) % 3600000000 - 1800000000
            raw[:, 25:28] = rng.uniform(-4, 4, (len(raw), 3))
            raw[:, 1] = (
                raw[:, 0].astype(np.int64) - rng.integers(100, 420, len(raw))
            ) % 2**32
        n = reader(raw, start, latest=True, unaided=True)
        c = np.array(list(fitted_reader(raw, start, geom)))
        delay = rng.integers(0, 80, 3)
        nt = aiding_receiver.inputs(raw, n, delay)
        ct = aiding_receiver.inputs(raw, c, delay)
        x = aiding_entry.features(ct)
        z = np.column_stack([aiding_entry.predict(t, x) for t in gates["helpers"]])
        z[:, 0] = evaluate(gps, aiding_symbolic.design(x), {}) > 0.5
        # Calibration is computed from the current covariance on each trajectory.
        # The external covariance schedule is prescribed during this entry-only test.
        r, g, s, p, d = aiding_reset.sample(rng, ep)
        d[14] = 1
        compass = ep % 2 == 0
        dt = rng.uniform(0.007, 0.025)
        base, prior_p = replay.prepare(follow_rng)
        g[19:] = base[1][:9]
        rotation = g[19:].reshape(3, 3)
        s[0] = base[0][3:9]
        s[1:] = base[2][:, 4:]
        initial = s.copy()
        prev_native = d.copy()
        prev_candidate = d.copy()
        for j, (row, no, co) in enumerate(zip(raw, n, c)):
            rn, gn = measurements(r, g, row, no)
            rc, gc = measurements(r, g, row, co)
            desired = dt**2 * (1e-7 if j >= delay[2] else 1e-4)
            factor = np.ones(24)
            factor[9:12] = np.sqrt(desired / np.diag(prior_p)[9:12])
            p = prior_p * factor[:, None] * factor[None, :]
            gyro = aiding_reset.learned_bias(
                reset, np.diag(p)[9:12], rotation, dt, compass
            )
            x[j, 9] = gyro
            mode = aiding_entry.predict(
                gates["entry"], aiding_entry.compose(x[j : j + 1], z[j : j + 1])
            )[0]
            gate = nt[j].astype(float)
            gate[9:11] = [dt, compass]
            ref = native(rn, gn, s, p, prev_native, gate)
            dc = prev_candidate.copy()
            dc[16] = 1
            if x[j, 1] and x[j, 2]:
                dc[15] = gyro
            if mode == 0:
                dc[[5, 6]] = 0
                dc[[8, 9, 10, 13]] = rc[0]
                rc[1] = 0
                got = aiding_reset.predicted(
                    reset, project, rc, gc, s, p, dc, position_tree=expression
                )
            else:
                got = s, p, dc
            prev_native, prev_candidate = ref[2], got[2]
            err = aiding_reset.error(ref, got)
            worst = np.maximum(err, worst)
            tested += 1
            if not np.all(err <= 1e-9):
                failures += 1
                if first is None:
                    first = {
                        "episode": ep,
                        "frame": j,
                        "errors": err.tolist(),
                        "native": ref[0][0].tolist(),
                        "fitted": got[0][0].tolist(),
                    }
            if ref[2][14] == 0 or mode == 0:
                skipped += int(np.max(abs(ref[0] - initial)) > 1e-9)
                altg = gc.copy()
                altr = rc.copy()
                altr[7] = co[18]
                altg[4:7] = co[20:23]
                altr[28:30] = co[23:25]
                delayed = aiding_reset.predicted(
                    reset, project, altr, altg, s, p, dc, position_tree=expression
                )
                wrong_delayed += int(np.max(np.abs(delayed[0] - ref[0])) > 1e-9)
                e, b, u = replay.run(
                    follow_rng, base, row[0], (no[31:34], co[31:34]), ref, got
                )
                follow_worst = np.maximum(follow_worst, e)
                follow_bad += b
                follow_updates += u
                records.append(
                    {
                        "episode": ep,
                        "frame": j,
                        "native_mode": ref[2][14],
                        "fitted_mode": int(mode),
                        "gps_age": int((rc[0] - rc[2]) % 2**32),
                        "native_state": ref[0][0].tolist(),
                        "fitted_state": got[0][0].tolist(),
                    }
                )
                break
    report = {
        "seed": 5604,
        "episodes": 48,
        "post_entry": {
            "seed": 5607,
            "frames": 96 * len(records),
            "updates": follow_updates,
            "failed_frames": follow_bad,
            "max_errors": follow_worst.tolist(),
        },
        "frames": tested,
        "entered": len(records),
        "failures": failures,
        "first": first,
        "max_state_covariance_diagnostics": worst.tolist(),
        "omit_reset_wrong_episodes": skipped,
        "delayed_packet_wrong_episodes": wrong_delayed,
        "entries": records,
    }
    dest = args.out / "results.json"
    if args.replay:
        if report != json.loads(dest.read_text()):
            raise ValueError("replay differs")
    else:
        dest.write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "entries"})
    if failures or follow_bad or len(records) != 48:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    experiment(p.parse_args())
