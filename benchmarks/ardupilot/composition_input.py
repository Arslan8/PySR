"""Compose checkpoint 007 operators on a new live callable."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.bilinear import BilinearMap
from pysr.recursive.vector_composition import VectorComposition, fit_vector_composition


def run(source, out):
    corpus = json.loads(
        (Path(__file__).parent / "checkpoints/007/results.json").read_text()
    )
    if corpus["source"] != SOURCE_REV:
        raise ValueError("source revision mismatch")
    library = {
        row["function"]: BilinearMap.unpack(row["model"])
        for row in corpus["results"]
        if row["status"] == "agreement"
    }
    bind = compile_library(
        source,
        out,
        "AP_Math/quaternion.cpp",
        "quaternion_probe.cpp",
        extra_flags=("-DAPM_BUILD_DIRECTORY=APM_BUILD_ArduCopter",),
    )
    ptr = np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS")
    rotate = bind("quaternion_rotate", None, ptr, ptr, ptr)

    def oracle(a, b):
        y = np.empty(3, dtype=np.float32)
        rotate(a.astype(np.float32), b.astype(np.float32), y)
        return y

    result = {
        "source": SOURCE_REV,
        "function": "quaternion_rotate",
        "status": "unrecovered",
    }
    stats = {}
    with (out / "queries.jsonl").open("w") as f:
        model = fit_vector_composition(
            oracle,
            (4, 3),
            library=library,
            statistics=stats,
            log=lambda row: print(json.dumps(row), file=f),
        )
    result["search"] = stats
    control_stats = {}
    with (out / "without_library.jsonl").open("w") as f:
        control = fit_vector_composition(
            oracle,
            (4, 3),
            library={},
            statistics=control_stats,
            log=lambda row: print(json.dumps(row), file=f),
        )
    result["without_library"] = {
        "model_found": control is not None,
        "search": control_stats,
    }
    if model is not None:
        result["model"] = model.pack()
        model = VectorComposition.unpack(json.loads(json.dumps(result["model"])))
        result["equation"] = model.equation(("q", "v"))
        grid = (itertools.product((-1, 0, 1), repeat=n) for n in (4, 3))
        failures = sum(
            not np.array_equal(model(a, b), oracle(np.array(a), np.array(b)))
            for a, b in itertools.product(*grid)
        )
        rng = np.random.default_rng(267)
        errors = []
        for _ in range(512):
            a, b = (rng.uniform(-1, 1, n).astype(np.float32) for n in (4, 3))
            errors.append(float(np.max(np.abs(model(a, b) - oracle(a, b)))))
        # Repeat the wider checkpoint 007 stress range with its original threshold.
        wide_rng = np.random.default_rng(267)
        wide_errors = []
        for _ in range(512):
            a, b = (wide_rng.uniform(-8, 8, n).astype(np.float32) for n in (4, 3))
            wide_errors.append(float(np.max(np.abs(model(a, b) - oracle(a, b)))))
        result["wide_float32"] = {
            "calls": 512,
            "absolute_tolerance": 3e-5,
            "failures": sum(e > 3e-5 for e in wide_errors),
            "max_absolute_error": max(wide_errors),
        }
        result.update(
            status="finite_domain_agreement"
            if failures == 0 and max(errors) <= 2e-6
            else "mismatch",
            grid_calls=2187,
            grid_failures=failures,
            dense_calls=512,
            dense_max_error=max(errors),
            dense_tolerance=2e-6,
        )
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.source.resolve(), args.out.resolve())
