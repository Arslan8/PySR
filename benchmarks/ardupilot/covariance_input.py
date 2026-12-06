"""Compile exact EKF2 member definitions with isolated covariance storage."""

import argparse
import ctypes as ct
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.matrix_update import MatrixUpdate, fit_matrix_update

SOURCE = "libraries/AP_NavEKF2/AP_NavEKF2_core.cpp"
METHODS = {"ForceSymmetry": 1, "CopyCovariances": 2}


def definition(source, entry):
    lines = (source / entry["path"]).read_bytes().splitlines(keepends=True)
    body = b"".join(lines[entry["line"] - 1 : entry["end_line"]]).rstrip(b"\r\n")
    if entry["parse_error"] or hashlib.sha256(body).hexdigest() != entry["body_hash"]:
        raise ValueError("definition does not match pinned inventory")
    return body


def run(source, inventory, out):
    if json.loads((inventory / "inventory.json").read_text())["commit"] != SOURCE_REV:
        raise ValueError("unexpected inventory revision")
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as f:
        entries = [
            r
            for line in f
            if (r := json.loads(line))["path"]
            in (SOURCE, SOURCE.replace("EKF2", "EKF3"))
        ]
    out.mkdir(parents=True, exist_ok=True)
    cpp = [
        "#include <cstring>",
        "#include <cstdint>",
        "using ftype=float;",
        "struct NavEKF2_core { float P[24][24],nextP[24][24]; uint8_t stateIndexLim;",
        "void ForceSymmetry(); void CopyCovariances(); };",
    ]
    identities = {}
    for name in METHODS:
        (entry,) = [r for r in entries if r["signature"] == f"NavEKF2_core::{name}()"]
        body = definition(source, entry)
        identities[name] = entry
        cpp.extend(
            [
                body.decode(),
                f'extern "C" void probe_{name}(float* p,const float* next,uint8_t k) {{',
                "NavEKF2_core core; core.stateIndexLim=k; memcpy(core.P,p,sizeof(core.P));",
                "memcpy(core.nextP,next,sizeof(core.nextP));",
                f"core.{name}(); memcpy(p,core.P,sizeof(core.P)); }}",
            ]
        )
    wrapper = out / "members.cpp"
    wrapper.write_text("\n".join(cpp) + "\n")
    bind = compile_library(source, out, None, wrapper.resolve())
    ptr = np.ctypeslib.ndpointer(np.float32, ndim=2, flags="C_CONTIGUOUS")
    results = []
    for name, arity in METHODS.items():
        native = bind("probe_" + name, None, ptr, ptr, ct.c_uint8)

        def oracle(inputs, k, native=native):
            if not 0 <= k < 24:
                raise ValueError("invalid active limit")
            p = np.array(inputs[0], dtype=np.float32, order="C", copy=True)
            other = np.ascontiguousarray(inputs[-1], dtype=np.float32)
            native(p, other, k)
            return p

        row = {**identities[name], "status": "unrecovered"}
        results.append(row)
        with gzip.open(out / (name + ".jsonl.gz"), "wt") as stream:
            model = fit_matrix_update(
                oracle, 24, arity, log=lambda r: print(json.dumps(r), file=stream)
            )
        if model is None:
            continue
        row["model"] = model.pack()
        model = MatrixUpdate.unpack(json.loads(json.dumps(row["model"])))
        grid_failed = dense_failed = 0
        rng = np.random.default_rng(901)
        zeros = tuple(np.zeros((24, 24)) for _ in range(arity))
        for k in range(24):
            for mat in zeros:
                for idx in np.ndindex(mat.shape):
                    mat[idx] = 1
                    grid_failed += int(
                        not np.array_equal(model(zeros, k), oracle(zeros, k))
                    )
                    mat[idx] = 0
            for _ in range(24):
                mats = tuple(
                    rng.uniform(-16, 16, (24, 24)).astype(np.float32)
                    for _ in range(arity)
                )
                dense_failed += int(
                    not np.array_equal(
                        model(mats, k).astype(np.float32), oracle(mats, k)
                    )
                )
        extreme = tuple(
            np.full((24, 24), np.finfo(np.float32).max, dtype=np.float32)
            for _ in range(arity)
        )
        row["max_float32_mismatched_cells"] = int(
            np.count_nonzero(
                model(extreme, 23).astype(np.float32) != oracle(extreme, 23)
            )
        )
        row.update(
            status="bounded_agreement"
            if grid_failed == dense_failed == 0
            else "mismatch",
            basis_calls=24 * 24 * 24 * arity,
            basis_failures=grid_failed,
            dense_calls=576,
            dense_failures=dense_failed,
        )
    (other,) = [r for r in entries if r["signature"] == "NavEKF3_core::ForceSymmetry()"]
    # Both inventory signatures are one line. Compare the entire braced body.
    sibling = definition(source, other).split(b"\n", 1)[1]
    main = definition(source, identities["ForceSymmetry"]).split(b"\n", 1)[1]
    comparison = {"comparison_target": other, "identical_braced_body": sibling == main}
    (out / "results.json").write_text(
        json.dumps(
            {
                "commit": SOURCE_REV,
                "results": results,
                "version_comparison": comparison,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    run(args.source, args.inventory, args.out)
