"""Learn rotation constructors from live calls with three angle inputs."""

import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.harmonic_product import HarmonicProduct, fit_harmonic_product


def run(source, inventory, out):
    if json.loads((inventory / "inventory.json").read_text())["commit"] != SOURCE_REV:
        raise ValueError("wrong inventory revision")
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    ptr = np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS")
    reports = []
    frozen = {}
    tol = 5e-7
    for unit, wrapper, width, tasks in [
        (
            "matrix3",
            "euler_matrix_probe.cpp",
            9,
            [("matrix_euler", 26), ("matrix_euler312", 92)],
        ),
        (
            "quaternion",
            "euler_quat_probe.cpp",
            4,
            [("quat_euler", 421), ("quat_euler_vector", 436)],
        ),
    ]:
        path = f"libraries/AP_Math/{unit}.cpp"
        bind = compile_library(
            source,
            out / unit,
            "AP_Math/" + unit + ".cpp",
            wrapper,
            extra_flags=("-DAPM_BUILD_DIRECTORY=APM_BUILD_ArduCopter",),
        )
        for name, line in tasks:
            (entry,) = [r for r in rows if r["path"] == path and r["line"] == line]
            native = bind(name, None, ptr, ptr)

            def oracle(x, native=native, width=width):
                y = np.empty(width, np.float32)
                native(np.ascontiguousarray(x, dtype=np.float32), y)
                return y

            transfer = name == "quat_euler_vector"
            if transfer:
                model = frozen.get("quat_euler")
            else:
                with (out / (name + ".jsonl")).open("w") as log:
                    model = fit_harmonic_product(
                        oracle,
                        [(-np.pi, np.pi)] * 3,
                        atol=tol,
                        log=lambda r: print(json.dumps(r), file=log),
                    )
            result = {
                **entry,
                "function": name,
                "model_source": "quat_euler" if transfer else name,
                "status": "unrecovered",
            }
            reports.append(result)
            if model is None:
                continue
            result["model"] = model.pack()
            model = HarmonicProduct.unpack(json.loads(json.dumps(result["model"])))
            frozen[name] = model
            result["equations"] = model.equations(("roll", "pitch", "yaw"))
            for key, xs in (
                (
                    "grid",
                    list(itertools.product(np.linspace(-np.pi, np.pi, 17), repeat=3)),
                ),
                (
                    "independent",
                    np.random.default_rng(813).uniform(-np.pi, np.pi, (1024, 3)),
                ),
            ):
                # Compare both at the same ABI-representable angles.
                xs = np.asarray(xs, dtype=np.float32)
                errors = np.max(
                    np.abs(model(xs) - np.stack([oracle(x) for x in xs])), axis=1
                )
                result[key] = {
                    "calls": len(xs),
                    "failures": int(np.sum(errors > tol)),
                    "max_abs": float(np.max(errors)),
                }
            result["status"] = (
                "domain_agreement"
                if not (result["grid"]["failures"] or result["independent"]["failures"])
                else "mismatch"
            )
    (out / "results.json").write_text(
        json.dumps(
            {"source": SOURCE_REV, "absolute_tolerance": tol, "results": reports},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "inventory", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    run(args.source.resolve(), args.inventory, args.out.resolve())
