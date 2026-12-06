"""Drive ArduPilot's unmodified Replay EKF2 with generated numerical DAL records."""

import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from run import SOURCE_REV, git


def formats(source, out):
    if git(source, "rev-parse", "HEAD") != SOURCE_REV or git(
        source, "status", "--porcelain", "--", "libraries", "Tools/Replay"
    ):
        raise ValueError("Replay needs the pinned clean sources")
    tool = out / "replay_formats"
    subprocess.run(
        [
            "g++",
            "-std=gnu++17",
            "-Wno-trigraphs",
            "-DCONFIG_HAL_BOARD=3",
            "-DCONFIG_HAL_BOARD_SUBTYPE=-1",
            "-DAPM_BUILD_DIRECTORY=APM_BUILD_Replay",
            "-DHAL_NAVEKF2_AVAILABLE=1",
            "-D__AP_LINE__=__LINE__",
            f"-I{source}/libraries",
            f"-I{source}/build/sitl/libraries/GCS_MAVLink",
            Path(__file__).with_name("replay_formats.cpp"),
            "-o",
            tool,
        ],
        check=True,
    )
    schema = {}
    for line in subprocess.check_output([tool], text=True).splitlines():
        i, length, name, fmt, labels = line.split("\t")
        schema[name] = int(i), int(length), fmt, labels
    return schema


def numeric_inputs(seed, n, barometer):
    if n < 1:
        raise ValueError("at least one frame is required")
    rng = np.random.default_rng(seed)
    dt = 0.01
    accel = np.r_[rng.uniform(-1, 1, 2), -9.8]
    increments = rng.normal(0, 0.0002, (n, 6))
    increments[:, 3:] += dt * accel
    pressure = (
        [
            [1000 + j * 10, float(np.float32(rng.normal(0, 0.08)))]
            for j in range(0, n, 8)
        ]
        if barometer
        else []
    )
    return increments, pressure


def gps_inputs(seed, n):
    rng = np.random.default_rng([seed, 1])
    fixes = {}
    for j in range(0, n, 10):
        lat, lon, alt = rng.integers(-4, 5, 3).tolist()
        fixes[1000 + 10 * j] = [
            *rng.normal(0, 0.02, 3).astype(np.float32).tolist(),
            350000000 + lat,
            1400000000 + lon,
            alt,
        ]
    return fixes


def compass_inputs(seed, n):
    rng = np.random.default_rng([seed, 2])
    return {
        1000000 + j * 10000: rng.normal([300, 60, 200], 1).astype(np.float32).tolist()
        for j in range(0, n, 5)
    }


def make_input(path, schema, seed, n, barometer, *, gps=False, compass=False):
    increments, pressure = numeric_inputs(seed, n, barometer)
    fixes = gps_inputs(seed, n) if gps else {}
    fields = compass_inputs(seed, n) if compass else {}
    heights = dict(pressure)
    dt = 0.01
    with path.open("wb") as f:
        for name, (i, length, fmt, labels) in schema.items():
            f.write(
                b"\xa3\x95\x80"
                + struct.pack(
                    "<BB4s16s64s",
                    i,
                    length,
                    name.encode(),
                    fmt.encode(),
                    labels.encode(),
                )
            )

        def record(name, *values):
            i, length, fmt, _ = schema[name]
            payload = struct.pack("<" + fmt, *values)
            if len(payload) + 3 != length:
                raise ValueError(f"unexpected {name} schema")
            f.write(b"\xa3\x95" + bytes([i]) + payload)

        for j, row in enumerate(increments):
            now = 1000000 + j * 10000
            record("RFRH", now, 0)
            if j == 0:
                record(
                    "RFRN",
                    350000000,
                    1400000000,
                    0,
                    1.0,
                    64 * 1024 * 1024,
                    0.0,
                    0.0,
                    0.0,
                    0,
                    2,
                    0,
                )
                record("RISH", 100, 0, 0, dt, 1, 1)
                record("RBRH", 0, int(barometer))
                if gps:
                    record("RGPH", 1, 0)
                    record("RGPI", 0, 0, 0, 0.06, 31, 3, 12, 0)
                if compass:
                    record("RMGH", 0.1, 1, 1, 0, 1, 0, 1, 0)
            if now // 1000 in fixes:
                fix = fixes[now // 1000]
                record(
                    "RGPJ",
                    now // 1000,
                    *fix[:3],
                    0.25,
                    0,
                    0,
                    0,
                    *fix[3:],
                    0.5,
                    0.5,
                    80,
                    0,
                )
            if now in fields:
                field = fields[now]
                record("RMGI", now, 0, 0, 0, *field, 1, 1, 1, 0)
            record("RISI", *row[3:], *row[:3], dt, dt, 15, 0)
            if now // 1000 in heights:
                record("RBRI", now // 1000, heights[now // 1000], 1, 0)
            record("RFRF", 2 | 16, 0)
    return increments, pressure


def execute(
    source, out, seed, n, barometer=True, *, gps=False, compass=False, diagnostics=False
):
    from pymavlink import mavutil

    out.mkdir(parents=True, exist_ok=True)
    binary = source / "build/sitl/tool/Replay"
    schema = formats(source, out)
    path = out / "inputs.bin"
    raw, pressure = make_input(
        path, schema, seed, n, barometer, gps=gps, compass=compass
    )
    # Fresh log directory per invocation prevents stale outputs from being selected.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        proc = subprocess.run(
            [binary, "--force-ekf2", "--parm", "EK2_IMU_MASK=1", path.resolve()],
            cwd=tmp,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=60,
            check=False,
        )
        (out / "console.txt").write_bytes(proc.stdout)
        proc.check_returncode()
        (log,) = Path(tmp).glob("logs/*.BIN")
        reader = mavutil.mavlink_connection(str(log))
        records = []
        channels = ["NKF1", "NKQ"] + (["NKF3", "NKF4"] if diagnostics else [])
        while (msg := reader.recv_match(type=channels)) is not None:
            records.append(msg.to_dict())
        if not records:
            raise ValueError("Replay emitted no EKF2 outputs")
    report = {
        "revision": SOURCE_REV,
        "seed": seed,
        "frames": n,
        "raw_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "pressure_inputs": pressure,
        "gps": gps,
        "gps_inputs": list(gps_inputs(seed, n).items()) if gps else [],
        "compass": compass,
        "compass_inputs": list(compass_inputs(seed, n).items()) if compass else [],
        "first_delta_velocity": raw[0, 3:].astype(np.float32).tolist(),
        "records": records,
    }
    (out / "observations.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    return raw, report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=6330)
    p.add_argument("--frames", type=int, default=128)
    p.add_argument("--no-barometer", action="store_true")
    args = p.parse_args()
    _, report = execute(
        args.source.resolve(),
        args.out.resolve(),
        args.seed,
        args.frames,
        not args.no_barometer,
    )
    print(args.seed, len(report["records"]))
