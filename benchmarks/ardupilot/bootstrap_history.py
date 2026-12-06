"""Identify the output-history reset's routing from distinct numerical inputs."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import imu_schedule
import numpy as np
from run import SOURCE_REV


def experiment(source, inventory, out):
    bind, digest = imu_schedule.build_oracle(
        source, inventory, out / "native", bootstrap=True
    )
    ptr = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
    fn = bind("reset_output", None, ptr, ct.c_uint, ptr)

    def observe(u, depth):
        y = np.empty(22 + 10 * depth)
        fn(u, depth, y)
        return y

    def trial(rng, depth):
        u = rng.normal(size=32 + 10 * depth)
        return u, observe(u, depth)

    rng = np.random.default_rng(6210)
    u, y = trial(rng, 1)
    # The interface declares each history entry to have the same record type.
    # Learn a separate map for the current, delayed and first stored record.
    slots = []
    for value in y:
        matches = np.flatnonzero(u == value)
        if len(matches) != 1:
            raise ValueError("reset is outside the unique-source copy family")
        slots.append(int(matches[0]))
    rng = np.random.default_rng(6211)
    failures = 0
    peak = 0.0
    for i in range(4096):
        depth = [1, 2, 4, 13, 31, 255][i % 6]
        u, y = trial(rng, depth)
        error = float(np.max(np.abs(y - u[slots[:22] + slots[22:] * depth])))
        failures += error != 0
        peak = max(peak, error)
    return {
        "revision": SOURCE_REV,
        "wrapper": digest,
        "slots": slots,
        "held_out": 4096,
        "failures": failures,
        "max_error": peak,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "inventory", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    result = experiment(args.source, args.inventory, args.out)
    (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
