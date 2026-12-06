"""Identify native Matrix3f operations from repeated calls on flat buffers."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.indexed import (
    IndexedOperator,
    fit_indexed_callable,
    fit_indexed_projection,
)


def signed_basis(n):
    basis = np.eye(n)
    return [np.zeros(n), *basis, *(-basis)]


def run(source, out):
    bind = compile_library(source, out, "AP_Math/matrix3.cpp", "matrix_probe.cpp")
    ptr = np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS")
    results = []
    for name, n, m in (
        ("matrix_product", 9, 9),
        ("matrix_vector", 3, 3),
        ("transpose_vector", 3, 3),
    ):
        native = bind(name, None, ptr, ptr, ptr)

        def oracle(a, b, m=m, native=native):
            y = np.empty(m, dtype=np.float32)
            native(a.astype(np.float32), b.astype(np.float32), y)
            return y

        with (out / (name + ".jsonl")).open("w") as log:
            stats = {}
            model = fit_indexed_callable(
                oracle,
                (9, n),
                statistics=stats,
                exact_tolerance=0.0,
                log=lambda row: print(json.dumps(row), file=log),
            )
        frozen = IndexedOperator.decode(model.encode())
        results.append(
            {
                "name": name,
                "operator_id": f"op_{len(results) + 1:02d}",
                "model": json.loads(model.encode()),
                "equation": str(model),
                "search": stats,
            }
        )
        rng = np.random.default_rng(104)
        samples = (
            (
                rng.uniform(-8, 8, 9).astype(np.float32),
                rng.uniform(-8, 8, n).astype(np.float32),
            )
            for _ in range(512)
        )
        for label, inputs, tol in (
            ("signed_basis", itertools.product(signed_basis(9), signed_basis(n)), 0),
            ("dense_float32", samples, 2e-5),
        ):
            errors = []
            for a, b in inputs:
                prediction = frozen.predict_flat(a, b, output_length=m)
                errors.append(float(np.max(np.abs(prediction - oracle(a, b)))))
            results[-1][label] = {
                "calls": len(errors),
                "tolerance": tol,
                "max_absolute_error": max(errors),
                "failures": sum(e > tol for e in errors),
            }
    native_xy = bind("matrix_xy", None, ptr, ptr, ptr)

    def xy_rows(rng, count):
        for _ in range(count):
            a, b = (rng.integers(-8, 9, n).astype(np.float32) for n in (9, 3))
            y = np.empty(2, dtype=np.float32)
            native_xy(a, b, y)
            yield a, b, y

    rng = np.random.default_rng(0)
    train, selection = list(xy_rows(rng, 12)), list(xy_rows(rng, 6))
    with (out / "matrix_xy.jsonl").open("w") as log:
        for split, rows in (("training", train), ("selection", selection)):
            for a, b, y in rows:
                print(
                    json.dumps(
                        {
                            "split": split,
                            "a": a.tolist(),
                            "b": b.tolist(),
                            "y": y.tolist(),
                        }
                    ),
                    file=log,
                )
    library = [
        (IndexedOperator.decode(json.dumps(row["model"])), size)
        for row, size in zip(results, (9, 3, 3))
    ]
    projected = fit_indexed_projection(
        train, validation_data=selection, library=library
    )
    consumer = {"name": "Matrix3f::mulXY", "status": "unrecovered"}
    if projected is not None:
        observed = list(xy_rows(np.random.default_rng(104), 512))
        failures = sum(
            not np.array_equal(projected.predict_flat(a, b), y) for a, b, y in observed
        )
        operator_id = next(
            row["operator_id"]
            for row in results
            if row["model"] == json.loads(projected.operator.encode())
        )
        basis_failures = 0
        for a, b in itertools.product(signed_basis(9), signed_basis(3)):
            y = np.empty(2, dtype=np.float32)
            native_xy(a.astype(np.float32), b.astype(np.float32), y)
            basis_failures += int(not np.array_equal(projected.predict_flat(a, b), y))
        consumer.update(
            equation=f"gather({operator_id}(A, v), {list(projected.indices)})",
            signed_basis={"calls": 133, "failures": basis_failures},
            status="sample_agreement"
            if failures == 0 and basis_failures == 0
            else "mismatch",
            model=json.loads(projected.operator.encode()),
            source_length=projected.source_length,
            indices=projected.indices,
            calls=len(observed),
            failures=failures,
        )
    (out / "results.json").write_text(
        json.dumps(
            {"source": SOURCE_REV, "results": results, "consumer": consumer},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.source.resolve(), args.out.resolve())
