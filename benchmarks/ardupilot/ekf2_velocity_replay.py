"""Replay a frozen scalar velocity-increment model on an actual EKF2 SITL log."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pymavlink import mavutil

from pysr.recursive import RecursivePySRRegressor


def replay(log_path, model_path):
    model = RecursivePySRRegressor.load(model_path)
    fields = {
        "NKF1": ("VD",),
        "GPS": ("VZ", "Status"),
        "BARO": ("Alt", "CRt"),
        "IMU": ("AccZ",),
    }
    data = {name: {} for name in fields}
    log = mavutil.mavlink_connection(str(log_path))
    try:
        while (m := log.recv_match(type=list(fields))) is not None:
            if getattr(m, "I", 0) or getattr(m, "C", 0):
                continue
            name = m.get_type()
            data[name][m.TimeUS] = [getattr(m, k) for k in fields[name]]
    finally:
        log.close()
    t = np.array(sorted(data["NKF1"]))
    velocity = np.array([data["NKF1"][stamp][0] for stamp in t])
    valid = np.ones(len(t), dtype=bool)
    channels = {}
    for name, age in (("IMU", 100000), ("BARO", 250000), ("GPS", 500000)):
        times = np.array(sorted(data[name]))
        if not len(times):
            raise ValueError(f"missing {name} samples")
        idx = np.searchsorted(times, t, side="right") - 1
        valid &= (idx >= 0) & (t - times[idx] < age)
        channels[name] = np.array([data[name][stamp] for stamp in times[idx]])
    valid &= (channels["GPS"][:, 1] >= 3) & (channels["BARO"][:, 0] > 2)
    edges = np.flatnonzero(valid[:-1] & valid[1:] & (np.diff(t) < 200000))
    if not len(edges):
        raise ValueError("no valid consecutive EKF2 epochs")
    segments = np.split(edges, np.flatnonzero(np.diff(edges) != 1) + 1)
    errors = []
    durations = []
    for segment in segments:
        start = int(segment[0])
        predicted = velocity[start]
        durations.append(float((t[segment[-1] + 1] - t[start]) * 1e-6))
        for i in segment:
            dt = (t[i + 1] - t[i]) * 1e-6
            x = np.array(
                [
                    [
                        velocity[i],
                        channels["GPS"][i + 1, 0],
                        -channels["BARO"][i + 1, 1],
                        channels["IMU"][i + 1, 0] + 9.80665,
                        dt,
                    ]
                ]
            )
            single = velocity[i] + model.predict(x)[0]
            x[0, 0] = predicted
            predicted += model.predict(x)[0]
            errors.append(
                [
                    single - velocity[i + 1],
                    predicted - velocity[i + 1],
                    velocity[start] - velocity[i + 1],
                ]
            )
    e = np.array(errors)
    return {
        "flight_sha256": hashlib.sha256(log_path.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(
            (model_path / "model.json").read_bytes()
        ).hexdigest(),
        "equation": model.export_model(),
        "steps": len(edges),
        "segment_seconds": durations,
        "rmse_m_s": dict(
            zip(
                ("observed_previous", "free_rollout", "constant_from_reset"),
                np.sqrt(np.mean(e**2, axis=0)).tolist(),
            )
        ),
        "max_rollout_error_m_s": float(np.max(np.abs(e[:, 1]))),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("flight", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("result", type=Path)
    a = p.parse_args()
    a.result.write_text(
        json.dumps(replay(a.flight, a.model), indent=2, allow_nan=False) + "\n"
    )
