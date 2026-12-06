"""Bind indexed unary uint32 functions and audit recovered expressions."""

import argparse
import ctypes as ct
import gzip
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from random import Random

import tree_sitter_cpp
from native import compile_library
from run import SOURCE_REV
from tree_sitter import Language, Parser, Query, QueryCursor

from pysr.recursive.unsigned import UnsignedMap, fit_unsigned_callable

HEADER = "libraries/AP_Math/AP_Math.h"


def discover(source, inventory):
    """Use the inventory for identity and the syntax tree for the binding ABI."""
    if json.loads((inventory / "inventory.json").read_text())["commit"] != SOURCE_REV:
        raise ValueError("inventory revision mismatch")
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as stream:
        records = {
            r["line"]: r for line in stream if (r := json.loads(line))["path"] == HEADER
        }
    language = Language(tree_sitter_cpp.language())
    root = Parser(language).parse((source / HEADER).read_bytes()).root_node
    functions = (
        QueryCursor(Query(language, "(function_definition) @f"))
        .captures(root)
        .get("f", [])
    )
    for fn in sorted(functions, key=lambda n: n.start_byte):
        field = fn.child_by_field_name
        if (
            fn.has_error
            or b"constexpr" not in [x.text for x in fn.named_children]
            or field("type") is None
            or field("type").text != b"uint32_t"
        ):
            continue
        decl = field("declarator")
        if decl.type != "function_declarator":
            continue
        params = decl.child_by_field_name("parameters").named_children
        if (
            len(params) != 1
            or params[0].child_by_field_name("type") is None
            or params[0].child_by_field_name("type").text != b"uint32_t"
        ):
            continue
        name = decl.child_by_field_name("declarator")
        arg = params[0].child_by_field_name("declarator")
        if (
            name is None
            or arg is None
            or name.type != "identifier"
            or arg.type != "identifier"
        ):
            continue
        r = records[fn.start_point.row + 1]
        if hashlib.sha256(fn.text).hexdigest() != r["body_hash"]:
            raise ValueError("inventory definition hash mismatch")
        yield name.text.decode(), arg.text.decode(), field("body"), r


def source_rule(body, arg):
    # Only this small unsigned arithmetic grammar is certified by the audit.
    stmts = body.named_children
    if len(stmts) != 1 or stmts[0].type != "return_statement":
        return None
    expr = stmts[0].named_children[0]
    if expr.type != "binary_expression" or len(expr.children) != 3:
        return None
    a, op, b = expr.children
    if a.type != "identifier" or b.type != "identifier":
        return None
    a, b = a.text.decode(), b.text.decode()
    if (a == arg) == (b == arg):
        return None
    constant = b if a == arg else a
    if op.text == b"*":
        return "affine", constant
    if op.text == b"/":
        return ("divide" if a == arg else "reciprocal"), constant
    return None


def run(source, inventory, out):
    out.mkdir(parents=True, exist_ok=True)
    targets = list(discover(source, inventory))
    if not targets:
        raise ValueError("no bindings selected")
    cpp = ["#include <AP_Math/AP_Math.h>", "#include <type_traits>"]
    rules = {}
    for name, arg, body, _ in targets:
        rule = source_rule(body, arg)
        if rule is None:
            continue
        op, constant = rule
        rules[name] = rule
        cpp.extend(
            [
                f"static_assert(std::is_unsigned<decltype({constant})>::value);",
                f"static_assert({constant} > 0 && {constant} <= UINT32_MAX);",
                f'extern "C" uint32_t probe_{name}(uint32_t x) {{return {name}(x);}}',
                f'extern "C" uint32_t constant_{name}() {{return {constant};}}',
            ]
        )
    wrapper = out / "bindings.cpp"
    wrapper.write_text("\n".join(cpp) + "\n")
    bind = compile_library(source, out, None, wrapper.resolve())
    results = []
    for name, _, _, record in targets:
        row = {**record, "function": name, "status": "unsupported body"}
        results.append(row)
        if name not in rules:
            continue
        native = bind("probe_" + name, ct.c_uint32, ct.c_uint32)
        with (out / (name + ".jsonl")).open("w") as log:
            model = fit_unsigned_callable(
                native, log=lambda r: print(json.dumps(r), file=log)
            )
        row["status"] = "unrecovered"
        if model is None:
            continue
        row["model"] = asdict(model)
        frozen = UnsignedMap(**json.loads(json.dumps(row["model"])))
        row["equation"] = frozen.equation()
        op, _ = rules[name]
        literal = bind("constant_" + name, ct.c_uint32)()
        certified = frozen == UnsignedMap(32, op, literal)
        rng = Random(984)
        probes = [rng.randint(1, 2**32 - 1) for _ in range(2048)]
        failures = sum(frozen(x) != native(x) for x in range(1, 65536))
        wide = sum(frozen(x) != native(x) for x in probes)
        row.update(
            status="source_agreement"
            if certified and failures == wide == 0
            else "uncertified",
            resolved_constant=literal,
            source_operation=op,
            small_domain_failures=failures,
            wide_failures=wide,
        )
    (out / "results.json").write_text(
        json.dumps(
            {
                "commit": SOURCE_REV,
                "domain": [1, 2**32 - 1],
                "small_domain": [1, 65535],
                "wide_calls_per_target": 2048,
                "results": results,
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
