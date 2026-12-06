"""Learn a periodic vector field from isolated native EKF member calls."""

import argparse
import ctypes as ct
import gzip
import json
from pathlib import Path

import numpy as np
from covariance_input import definition
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.harmonic import HarmonicModel, fit_harmonic_callable


def oracles(source, inventory, out, versions=(2, 3)):
    if json.loads((inventory / "inventory.json").read_text())["commit"] != SOURCE_REV:
        raise ValueError("inventory revision mismatch")
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    out.mkdir(parents=True, exist_ok=True)
    targets = []
    for version in versions:
        cls = f"NavEKF{version}_core"
        prefix = f"libraries/AP_NavEKF{version}/AP_NavEKF{version}_core"
        (row,) = [
            r
            for r in rows
            if r["path"] == prefix + ".cpp"
            and r["signature"].startswith(cls + "::calcEarthRateNED(")
        ]
        body = definition(source, row).decode()
        constant_source = prefix + (".cpp" if version == 2 else ".h")
        (macro,) = [
            line
            for line in (source / constant_source).read_text().splitlines()
            if line.startswith("#define earthRate ")
        ]
        wrapper = out / f"member{version}.cpp"
        wrapper.write_text(
            "\n".join(
                [
                    "#include <AP_Math/AP_Math.h>",
                    macro,
                    'extern "C" unsigned precision_bits() {return 8*sizeof(ftype);}',
                    f"struct {cls} {{void calcEarthRateNED(Vector3F&,int32_t) const;}};",
                    body,
                    f'extern "C" void probe(int32_t x,double* y) {{ {cls} core; Vector3F v; core.calcEarthRateNED(v,x);',
                    "y[0]=v.x; y[1]=v.y; y[2]=v.z; }",
                ]
            )
            + "\n"
        )
        bind = compile_library(source, out / f"ekf{version}", None, wrapper.resolve())
        native = bind(
            "probe",
            None,
            ct.c_int32,
            np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS"),
        )

        def oracle(x, native=native):
            result = np.empty(3, np.float64)
            native(x, result)
            return result

        targets.append(
            ({**row, "native_precision": bind("precision_bits", ct.c_uint)()}, oracle)
        )
    return targets


def run(source, inventory, out):
    targets = oracles(source, inventory, out)
    bounds = (-900000000, 900000000)
    atol = 2e-11
    with (out / "queries.jsonl").open("w") as stream:
        model = fit_harmonic_callable(
            targets[0][1],
            bounds,
            atol=atol,
            log=lambda row: print(json.dumps(row), file=stream),
        )
    report = {
        "source": SOURCE_REV,
        "bounds": bounds,
        "atol": atol,
        "model": None if model is None else model.pack(),
        "results": [],
    }
    if model is not None:
        model = HarmonicModel.unpack(json.loads(json.dumps(model.pack())))
        # Fit an affine control on exactly the same training queries.
        samples = [
            json.loads(line)
            for line in (out / "queries.jsonl").read_text().splitlines()
        ]
        train = [r for r in samples if r["split"] == "training"]

        def affine_design(xs):
            return np.column_stack(
                [np.ones(len(xs)), (np.asarray(xs) - model.center) / model.radius]
            )

        affine = np.linalg.lstsq(
            affine_design([r["x"] for r in train]),
            np.array([r["y"] for r in train]),
            rcond=None,
        )[0]
        report["affine_control_weights"] = affine.tolist()
        for row, oracle in targets:
            result = {**row}
            for label, xs in (
                ("hundredth_degree_grid", np.arange(bounds[0], bounds[1] + 1, 100000)),
                (
                    "random_native_units",
                    np.random.default_rng(751).integers(
                        *bounds, endpoint=True, size=4096
                    ),
                ),
            ):
                expected = np.stack([oracle(int(x)) for x in xs])
                errors = np.max(np.abs(expected - model(xs)), axis=1)
                result[label] = {
                    "calls": len(xs),
                    "affine_control_failures": int(
                        np.count_nonzero(
                            np.max(
                                np.abs(affine_design(xs) @ affine - expected), axis=1
                            )
                            > atol
                        )
                    ),
                    "failures": int(np.count_nonzero(errors > atol)),
                    "max_abs": float(np.max(errors)),
                }
            report["results"].append(result)
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "inventory", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    run(args.source.resolve(), args.inventory, args.out.resolve())
