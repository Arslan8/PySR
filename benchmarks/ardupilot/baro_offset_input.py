"""Recover the isolated, unmodified EKF2 barometric-offset member update."""

import argparse
import ctypes as ct
import gzip
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
from covariance_input import definition
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.clipped import ClippedAffine, fit_clipped_affine


def run(source, inventory, out):
    if json.loads((inventory / "inventory.json").read_text())["commit"] != SOURCE_REV:
        raise ValueError("inventory revision mismatch")
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    (member,) = [
        r for r in rows if r["signature"] == "NavEKF2_core::calcFiltBaroOffset()"
    ]
    (helper,) = [
        r
        for r in rows
        if r["path"] == "libraries/AP_Math/AP_Math.cpp"
        and r["signature"].startswith("constrain_value_line(")
    ]
    out.mkdir(parents=True, exist_ok=False)
    wrapper = out / "member.cpp"
    wrapper.write_text(
        "\n".join(
            (
                "#include <AP_Math/AP_Math.h>",
                "template <typename T>",
                definition(source, helper).decode(),
                "struct NavEKF2_core { struct {ftype hgt;} baroDataDelayed; struct {Vector3F position;} stateStruct; ftype baroHgtOffset; void calcFiltBaroOffset(); };",
                definition(source, member).decode(),
                'extern "C" int bits() {return 8*sizeof(ftype);}',
                'extern "C" double update(double h,double z,double offset) {NavEKF2_core c{}; c.baroDataDelayed.hgt=h; c.stateStruct.position.z=z; c.baroHgtOffset=offset; c.calcFiltBaroOffset(); return c.baroHgtOffset;}',
            )
        )
    )
    bind = compile_library(
        source,
        out,
        None,
        wrapper.resolve(),
        extra_flags=("-DAP_INTERNALERROR_ENABLED=0",),
    )
    update = bind("update", ct.c_double, ct.c_double, ct.c_double, ct.c_double)
    rng = np.random.default_rng(3700)

    def inputs(n):
        return np.asarray(
            rng.uniform(-1, 1, (n, 3)) * rng.choice([0.5, 2.0, 10.0, 32.0], (n, 1)),
            np.float32,
        )

    def observe(x):
        return np.array([update(*row) for row in x])

    x, v = inputs(512), inputs(192)
    y, target = observe(x), observe(v)
    np.savez(
        out / "observations.npz",
        training=x,
        outputs=y,
        selection=v,
        selection_outputs=target,
    )
    model = fit_clipped_affine(x, y, validation_data=(v, target))
    (out / "model.json").write_text(json.dumps(asdict(model), indent=2) + "\n")
    model = ClippedAffine(**json.loads((out / "model.json").read_text()))
    atol = 3e-6

    def check(x):
        err = np.abs(model(x) - observe(x))
        return {
            "calls": len(x),
            "max_error": float(err.max()),
            "failures": int(np.count_nonzero(err > atol)),
        }

    grid = np.array(list(product(range(-16, 17), repeat=3)), dtype=np.float32)
    random = np.random.default_rng(3701).uniform(-32, 32, (8192, 3)).astype(np.float32)
    # Each system carries its own state from the same initial offset.
    rng = np.random.default_rng(3702)
    rollout_errors = []
    for _ in range(32):
        native = predicted = rng.uniform(-32, 32)
        for h, z in rng.uniform(-32, 32, (128, 2)):
            native = update(h, z, native)
            predicted = float(model(np.array([h, z, predicted])))
            rollout_errors.append(abs(predicted - native))
    affine = np.linalg.lstsq(np.column_stack((np.ones(len(x)), x)), y, rcond=None)[0]
    affine_error = np.abs(
        np.column_stack((np.ones(len(random)), random)) @ affine - observe(random)
    )
    report = {
        "revision": SOURCE_REV,
        "member": member,
        "helper": helper,
        "native_ftype_bits": bind("bits", ct.c_int)(),
        "input_order": [
            "delayed barometric height",
            "down position",
            "previous offset",
        ],
        "model": asdict(model),
        "training_calls": len(x),
        "selection_calls": len(v),
        "absolute_tolerance": atol,
        "integer_grid": check(grid),
        "random": check(random),
        "rollout": {
            "episodes": 32,
            "steps_per_episode": 128,
            "max_error": max(rollout_errors),
            "failures": int(np.count_nonzero(np.array(rollout_errors) > atol)),
        },
        "affine_control_random_max_error": float(affine_error.max()),
    }
    (out / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    run(args.source, args.inventory, args.out)
