"""Recover vector operations and reuse them in the native quaternion product."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.bilinear import BilinearMap, fit_bilinear_callable


def run(source, out):
    ptr = np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS")
    library = {}
    results = []
    for unit, wrapper, tasks in (
        (
            "vector3",
            "vector_probe.cpp",
            (("vector_dot", 3, 3, 1), ("vector_cross", 3, 3, 3)),
        ),
        (
            "quaternion",
            "quaternion_probe.cpp",
            (("quaternion_product", 4, 4, 4), ("quaternion_rotate", 4, 3, 3)),
        ),
    ):
        bind = compile_library(
            source,
            out / unit,
            f"AP_Math/{unit}.cpp",
            wrapper,
            extra_flags=("-DAPM_BUILD_DIRECTORY=APM_BUILD_ArduCopter",),
        )
        for name, n, q, m in tasks:
            native = bind(name, None, ptr, ptr, ptr)

            def oracle(a, b, native=native, m=m):
                y = np.empty(m, dtype=np.float32)
                native(a.astype(np.float32), b.astype(np.float32), y)
                return y

            with (out / (name + ".jsonl")).open("w") as stream:
                model = fit_bilinear_callable(
                    oracle,
                    (n, q),
                    library=library.values(),
                    log=lambda row: print(json.dumps(row), file=stream),
                )
            row = {"function": name, "status": "unrecovered"}
            results.append(row)
            if model is None:
                continue
            model = BilinearMap.unpack(json.loads(json.dumps(model.pack())))
            calls = [
                {
                    "operator": next(key for key, op in library.items() if op == dep),
                    "output_start": k,
                    "left_start": i,
                    "right_start": j,
                    "sign": sign,
                }
                for k, i, j, sign, dep in model.calls
            ]
            library[name] = model
            grid = [
                list(map(np.array, itertools.product((-1, 0, 1), repeat=d)))
                for d in (n, q)
            ]
            failures = sum(
                not np.array_equal(model(a, b), oracle(a, b))
                for a, b in itertools.product(*grid)
            )
            rng = np.random.default_rng(267)
            errors = []
            for _ in range(512):
                a, b = (rng.uniform(-8, 8, d).astype(np.float32) for d in (n, q))
                errors.append(float(np.max(np.abs(model(a, b) - oracle(a, b)))))
            row.update(
                model=model.pack(),
                dependencies=calls,
                domain_calls=len(grid[0]) * len(grid[1]),
                failures=failures,
                dense_calls=len(errors),
                dense_max_error=max(errors),
                dense_tolerance=3e-5,
                status="agreement"
                if failures == 0 and max(errors) <= 3e-5
                else "mismatch",
            )
            print(name, row["status"], flush=True)
    (out / "results.json").write_text(
        json.dumps({"source": SOURCE_REV, "results": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.source.resolve(), args.out.resolve())
