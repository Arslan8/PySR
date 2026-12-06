"""Compare fitted ground navigation with native Replay under sensor interventions."""

import argparse
import json
from pathlib import Path

import native_replay
import numpy as np
from cold_receiver import frozen
from gps_geometry import project_location
from replay_comparison import compare


def horizontal(ref):
    # Stationary healthy receiver, without an external origin or an aiding switch.
    fixes = dict(ref["gps_inputs"])
    wait = frozen("054")["pass_age"]
    geometry = frozen("053")
    origin = None
    position = np.zeros(2)
    errors = []
    for row in ref["records"]:
        if row["mavpackettype"] != "NKF1":
            continue
        stamp = row["TimeUS"] // 1000
        if stamp in fixes:
            point = fixes[stamp][3:5]
            if origin is None and stamp - min(fixes) >= wait:
                origin = point
            if origin is not None:
                position = project_location([*origin, *point], geometry).astype(
                    np.float32
                )
        errors.append(np.abs(position - np.array([row["PN"], row["PE"]])))
    err = np.array(errors)
    bad = np.flatnonzero(err.max(axis=1) > 1e-7)
    return {
        "peak_by_channel": err.max(axis=0).tolist(),
        "failures": len(bad),
        "first_failed_frame": int(bad[0]) if len(bad) else None,
    }


def run(source, out, seed, frames, *, baseline=False):
    rows = []
    for gps, compass in ((False, False), (False, True), (True, False), (True, True)):
        sub = out / f"gps-{int(gps)}-compass-{int(compass)}"
        raw, ref = native_replay.execute(
            source, sub, seed, frames, gps=gps, compass=compass, diagnostics=True
        )
        result = compare(
            raw,
            ref,
            held_startup_clock=True,
            pressure=ref["pressure_inputs"],
            gps=gps and not baseline,
            compass=() if baseline else ref["compass_inputs"],
        )
        if not baseline:
            result["horizontal"] = horizontal(ref)
        switches = []
        for msg in ref["records"]:
            if msg["mavpackettype"] == "NKF4":
                flags = [msg[key] for key in ("FS", "TS", "SS", "GPS")]
                if not switches or flags != switches[-1][1]:
                    switches.append([(msg["TimeUS"] - 1000000) // 10000, flags])
        result.update(
            gps=gps,
            compass=compass,
            native_status_changes=switches,
            native_events=[
                line
                for line in (sub / "console.txt").read_text().splitlines()
                if "EKF2 IMU" in line
            ],
        )
        result["first_native_gps_aiding_frame"] = next(
            (i for i, flags in switches if flags[2] & (1 << 13)), None
        )
        rows.append(result)
        (out / "results.json").write_text(
            json.dumps(rows, indent=2, allow_nan=False) + "\n"
        )
        print(gps, compass, result["failures"], result["first_difference"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=6400)
    parser.add_argument("--frames", type=int, default=4000)
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="compare the nine checkpoint 063 outputs",
    )
    args = parser.parse_args()
    run(
        args.source.resolve(),
        args.out.resolve(),
        args.seed,
        args.frames,
        baseline=args.baseline,
    )
