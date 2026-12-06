"""Fit two outputs of ArduPilot's isolated GPS origin-height correction."""

import argparse
import ctypes as ct
import gzip
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from covariance_input import definition
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.rational import RationalMap, fit_rational


def native_probe(source, inventory, out):
    if json.loads((inventory / "inventory.json").read_text())["commit"] != SOURCE_REV:
        raise ValueError("inventory revision mismatch")
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    (member,) = [
        r for r in rows if r["signature"] == "NavEKF2_core::correctEkfOriginHeight()"
    ]
    (helper,) = [
        r
        for r in rows
        if r["path"] == "libraries/AP_Math/AP_Math.cpp"
        and r["signature"].startswith("constrain_value_line(")
    ]
    header = (
        (source / "libraries/AP_NavEKF2/AP_NavEKF2_core.h").read_text().splitlines()
    )
    macros = [line for line in header if line.startswith("#define HGT_SOURCE_")]
    out.mkdir(parents=True, exist_ok=False)
    cpp = out / "member.cpp"
    cpp.write_text(
        "\n".join(
            [
                "#include <AP_Math/AP_Math.h>",
                *macros,
                "template <typename T>",
                definition(source, helper).decode(),
                """struct NavEKF2_core {
          struct {uint32_t time_ms;} imuDataDelayed;
          uint32_t lastOriginHgtTime_ms; uint8_t activeHgtSource;
          struct {Vector3F velocity, position;} stateStruct;
          struct {ftype hgt;} gpsDataDelayed;
          ftype ekfOriginHgtVar, gpsHgtAccuracy, P[24][24];
          double ekfGpsRefHgt; bool gpsAccuracyGood;
          void correctEkfOriginHeight();
        };""",
                definition(source, member).decode(),
                """extern "C" void update(const double *x,double *y,bool good,uint8_t mode,uint32_t previous,uint32_t now,double vx,double vy) {
          NavEKF2_core c{}; c.activeHgtSource=mode; c.stateStruct.velocity.x=vx; c.stateStruct.velocity.y=vy;
          c.lastOriginHgtTime_ms=previous; c.imuDataDelayed.time_ms=now;
          c.ekfOriginHgtVar=x[0]; c.gpsHgtAccuracy=x[1]; c.P[8][8]=x[2];
          c.stateStruct.position.z=x[3]; c.gpsDataDelayed.hgt=x[4];
          c.ekfGpsRefHgt=x[5]; c.gpsAccuracyGood=good;
          c.correctEkfOriginHeight();
          y[0]=c.ekfGpsRefHgt; y[1]=c.ekfOriginHgtVar; y[2]=c.lastOriginHgtTime_ms;
        }""",
            ]
        )
    )
    bind = compile_library(
        source,
        out,
        "AP_Math/vector2.cpp",
        cpp.resolve(),
        extra_flags=("-DAP_INTERNALERROR_ENABLED=0",),
    )
    ptr = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
    native = bind(
        "update",
        None,
        ptr,
        ptr,
        ct.c_bool,
        ct.c_uint8,
        ct.c_uint32,
        ct.c_uint32,
        ct.c_double,
        ct.c_double,
    )

    def observe(x, good=True, dt=200, *, mode=0, previous=123, velocity=(0.0, 0.0)):
        y = np.empty(3)
        native(
            np.ascontiguousarray(x, dtype=np.float64),
            y,
            good,
            mode,
            previous,
            (int(previous) + int(dt)) % 2**32,
            *velocity,
        )
        return y

    return observe, member, helper


def run(source, inventory, out):
    observe, member, helper = native_probe(source, inventory, out)

    def inputs(seed, n):
        return np.random.default_rng(seed).uniform(
            [0.1, 0.5, 1.0, -1, -1, -16], [4, 2, 4, 1, 1, 16], (n, 6)
        )

    x, v = inputs(3800, 512), inputs(3801, 128)

    def targets(x):
        y = np.stack([observe(row)[:2] for row in x])
        y[:, 0] -= x[:, 5]
        y[:, 1] -= x[:, 0]
        return y

    y, t = targets(x), targets(v)
    np.savez(out / "observations.npz", x=x, y=y, v=v, t=t)
    models = [fit_rational(x, y[:, j], validation_data=(v, t[:, j])) for j in range(2)]
    path = out / "model.json"
    path.write_text(json.dumps([asdict(m) for m in models], indent=2) + "\n")
    models = [RationalMap(**d) for d in json.loads(path.read_text())]

    def predict(x):
        return np.column_stack((x[:, 5] + models[0](x), x[:, 0] + models[1](x)))

    test = inputs(13802, 4096)
    atol = 1e-8

    def metrics(errors):
        e = np.abs(errors)
        return {
            "calls": len(e),
            "failed_calls": int(
                np.count_nonzero(np.any(~np.isfinite(e) | (e > atol), axis=1))
            ),
            "max_abs_error": e.max(axis=0).tolist(),
        }

    def compare(test, good=True, dt=200):
        return metrics(
            predict(test) - np.stack([observe(row, good, dt)[:2] for row in test])
        )

    errors = []
    for seed in range(32):
        sequence = inputs(13900 + seed, 64)
        actual = estimated = sequence[0, [5, 0]]
        for row in sequence:
            raw = row.copy()
            raw[[5, 0]] = actual
            actual = observe(raw)[:2]
            raw[[5, 0]] = estimated
            estimated = predict(raw[None, :])[0]
            errors.append(estimated - actual)
    rejected = test[:128].copy()
    rejected[:, 4] += 32.0
    report = {
        "revision": SOURCE_REV,
        "source": member,
        "helper": helper,
        "selection_calls": 128,
        "training_calls": 512,
        "dt_ms": 200,
        "atol": atol,
        "input_order": [
            "prior variance",
            "GPS height accuracy",
            "down-position variance",
            "down position",
            "delayed GPS height",
            "prior reference height",
        ],
        "model_outputs": ["reference height increment", "variance increment"],
        "models": [asdict(m) for m in models],
        "held_out": compare(test),
        "rollouts": metrics(errors),
        "disabled_gps_control": compare(test[:128], False),
        "innovation_gate_control": compare(rejected),
        "other_cadence_control": compare(test[:128], dt=800),
    }
    (out / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "inventory", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    run(a.source, a.inventory, a.out)
