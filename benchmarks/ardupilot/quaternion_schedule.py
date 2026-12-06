"""Audit exact frozen models and evaluate Float32 schedules from pinned C++."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import tree_sitter_cpp
from native import compile_library
from run import SOURCE_REV
from tree_sitter import Language, Parser

from pysr.recursive.bilinear import BilinearMap
from pysr.recursive.float_schedule import FloatSchedule, matches_polynomial
from pysr.recursive.vector_composition import VectorComposition

PATH = "libraries/AP_Math/quaternion.cpp"


def extract(body, fields):
    """Translate the straight-line subset of the two audited overloads."""
    env = {
        name: i
        for i, name in enumerate(("q1", "q2", "q3", "q4", *("v." + f for f in fields)))
    }
    ops = []

    def emit(op, i, j):
        ops.append((op, i, j))
        return 4 + len(fields) + len(ops) - 1

    def value(n):
        if n.type in ("identifier", "field_expression", "subscript_expression"):
            return env[n.text.decode()]
        if n.type == "binary_expression":
            left, op, right = n.children
            return emit(op.text.decode(), value(left), value(right))
        raise ValueError(f"unsupported value {n.type}")

    def children(n):
        return [v for v in n.named_children if v.type != "comment"]

    for stmt in children(body):
        if stmt.type == "declaration":
            decl = stmt.child_by_field_name("declarator")
            if stmt.child_by_field_name("type").text not in (
                b"Vector3<T>",
                b"QuaternionT<T>",
                b"T",
            ):
                raise ValueError("unsupported local type")
            if decl.type == "identifier":
                continue  # Uninitialized fields become available on assignment.
            dest, src = (decl.child_by_field_name(k) for k in ("declarator", "value"))
            if dest.type == "reference_declarator":
                if b"const" not in [
                    c.text for c in children(stmt)
                ] or src.text.decode() not in ("q1", "q2", "q3", "q4"):
                    raise ValueError(
                        "only const aliases of immutable input fields are supported"
                    )
                (dest,) = children(dest)
            if dest.type == "array_declarator" and src.type == "initializer_list":
                name = dest.child_by_field_name("declarator").text.decode()
                for i, elem in enumerate(children(src)):
                    env[f"{name}[{i}]"] = value(elem)
            elif dest.type == "identifier":
                name = dest.text.decode()
                if src.type == "identifier" and src.text == b"v":
                    for f in fields:
                        env[name + "." + f] = env["v." + f]
                else:
                    env[name] = value(src)
            else:
                raise ValueError("unsupported initializer")
        elif stmt.type == "expression_statement":
            (assign,) = children(stmt)
            if assign.type != "assignment_expression":
                raise ValueError("expected assignment")
            dest, op, src = assign.children
            name = dest.text.decode()
            tmp = value(src)
            if op.text == b"+=":
                tmp = emit("+", env[name], tmp)
            elif op.text != b"=":
                raise ValueError("unsupported assignment")
            env[name] = tmp
        elif stmt.type == "return_statement" and stmt == children(body)[-1]:
            (ident,) = children(stmt)
            return FloatSchedule(
                (4, len(fields)),
                tuple(ops),
                tuple(env[ident.text.decode() + "." + f] for f in fields),
            )
        else:
            raise ValueError(f"unsupported statement {stmt.type}")
    raise ValueError("missing return")


def run(source, inventory, out):
    if json.loads((inventory / "inventory.json").read_text())["commit"] != SOURCE_REV:
        raise ValueError("inventory mismatch")
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as f:
        rows = [r for line in f if (r := json.loads(line))["path"] == PATH]
    data = (source / PATH).read_bytes()
    tree = Parser(Language(tree_sitter_cpp.language())).parse(data)
    bind = compile_library(
        source,
        out,
        "AP_Math/quaternion.cpp",
        "quaternion_probe.cpp",
        extra_flags=("-DAPM_BUILD_DIRECTORY=APM_BUILD_ArduCopter",),
    )
    ptr = np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS")
    checks = Path(__file__).parent / "checkpoints"
    report = []
    for name, arg, fields in (
        ("quaternion_rotate", "Vector3<T>", ("x", "y", "z")),
        ("quaternion_product", "QuaternionT<T>", ("q1", "q2", "q3", "q4")),
    ):
        (row,) = [
            r
            for r in rows
            if r["signature"] == f"QuaternionT<T>::operator*(const {arg} &v) const"
        ]
        n = tree.root_node.descendant_for_point_range(
            (row["line"] - 1, 0), (row["line"] - 1, 1)
        )
        while n and n.type != "function_definition":
            n = n.parent
        if (
            not n
            or n.has_error
            or hashlib.sha256(n.text).hexdigest() != row["body_hash"]
        ):
            raise ValueError("source definition mismatch")
        schedule = extract(n.child_by_field_name("body"), fields)
        if name == "quaternion_rotate":
            model = VectorComposition.unpack(
                json.loads((checks / "008/results.json").read_text())["model"]
            )
        else:
            (item,) = [
                r
                for r in json.loads((checks / "007/results.json").read_text())[
                    "results"
                ]
                if r["function"] == name
            ]
            model = BilinearMap.unpack(item["model"])
        entry = {
            **row,
            "target": name,
            "frozen_checkpoint": "008" if name == "quaternion_rotate" else "007",
            "frozen_model_sha256": hashlib.sha256(
                json.dumps(model.pack(), sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "polynomial_match": matches_polynomial(schedule, model),
        }
        report.append(entry)
        if not entry["polynomial_match"]:
            continue
        entry["schedule"] = schedule.pack()
        schedule = FloatSchedule.unpack(json.loads(json.dumps(entry["schedule"])))
        native = bind(name, None, ptr, ptr, ptr)
        for scale in (1, 8):
            rng = np.random.default_rng(267)
            mismatches = prior_failures = 0
            max_error = 0.0
            with gzip.open(out / f"{name}-{scale}.jsonl.gz", "wt") as log:
                for _ in range(512):
                    a, b = (
                        rng.uniform(-scale, scale, n).astype(np.float32)
                        for n in schedule.lengths
                    )
                    y = np.empty(len(fields), dtype=np.float32)
                    native(a, b, y)
                    pred = schedule(a, b)
                    mismatches += int(
                        not np.array_equal(pred.view(np.uint32), y.view(np.uint32))
                    )
                    err = float(np.max(np.abs(model(a, b) - y)))
                    max_error = max(err, max_error)
                    prior_failures += int(err > 3e-5)
                    print(
                        json.dumps(
                            {
                                "a": a.tolist(),
                                "b": b.tolist(),
                                "native": y.tolist(),
                                "scheduled": pred.tolist(),
                            }
                        ),
                        file=log,
                    )
            entry[str(scale)] = {
                "calls": 512,
                "bit_mismatches": mismatches,
                "prior_errors_above_3e-5": prior_failures,
                "prior_max_abs": max_error,
            }
    (out / "results.json").write_text(
        json.dumps({"source": SOURCE_REV, "results": report}, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    run(args.source.resolve(), args.inventory, args.out.resolve())
