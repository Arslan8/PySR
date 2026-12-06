"""Try frozen library transitions on two native state/byte functions."""

import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
from random import Random

import numpy as np
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.byte_stream import ByteRecurrence


def run(source, out):
    path = Path(__file__).parent / "checkpoints/005/models.json"
    library = {
        name: ByteRecurrence(**data)
        for name, data in json.loads(path.read_text()).items()
    }
    bind = compile_library(source, out, "AP_Math/crc.cpp", "step_probe.cpp")
    results = []
    for bits, name in [(8, "crc8_dvb_s2"), (16, "crc_xmodem_update")]:
        native = bind(
            "step" + str(bits),
            None,
            ct.c_uint32,
            np.ctypeslib.ndpointer(np.uint16, ndim=1, flags="C_CONTIGUOUS"),
        )
        y = np.empty(256, dtype=np.uint16)
        candidates = {k: op for k, op in library.items() if op.bits == bits}
        initial = list(candidates)
        rng = Random(108)
        with (out / (name + ".jsonl")).open("w") as log:
            for _ in range(64):
                s, b = rng.randrange(1 << bits), rng.randrange(256)
                native(s, y)
                expected = int(y[b])
                candidates = {
                    k: op for k, op in candidates.items() if op.step(s, b) == expected
                }
                print(
                    json.dumps(
                        {
                            "state": s,
                            "byte": b,
                            "output": expected,
                            "surviving_models": list(candidates),
                        }
                    ),
                    file=log,
                )
        r = {
            "function": name,
            "bits": bits,
            "candidates": initial,
            "selected": list(candidates),
        }
        results.append(r)
        # Multiple source labels may store the exact same transition.
        transitions = {
            (op.family, op.bits, op.coefficients): op for op in candidates.values()
        }
        r["distinct_transitions"] = len(transitions)
        if len(transitions) != 1:
            r["status"] = "unresolved"
            continue
        op = next(iter(transitions.values()))
        # For an affine XOR map, f(s,b) = f(s,0) XOR f(0,b) XOR f(0,0).
        # This evaluates 256 byte values together without rebuilding the state term.
        byte_terms = np.array(
            [op.step(0, b) ^ op.step(0, 0) for b in range(256)], dtype=np.uint16
        )
        failures = 0
        for s in range(1 << bits):
            native(s, y)
            prediction = (
                op.step(s, 0) ^ byte_terms
                if op.family == "xor"
                else np.array([op.step(s, b) for b in range(256)], dtype=np.uint16)
            )
            failures += int(np.count_nonzero(y != prediction))
        r.update(
            calls=(1 << bits) * 256,
            failures=failures,
            status="exhaustive_agreement" if failures == 0 else "mismatch",
        )
    (out / "steps.json").write_text(
        json.dumps(
            {
                "source": SOURCE_REV,
                "library_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    run(args.source.resolve(), args.out.resolve())
