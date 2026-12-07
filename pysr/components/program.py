"""Portable scalar Julia programs. Only validated numeric literals reach source generation."""

import hashlib
import json
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

PRIMITIVES = {"+": 2, "-": 2, "*": 2, "/": 2, "square": 1, "abs": 1, "sqrt": 1}
DOMAIN = "Finite scalar inputs; ordered IEEE operations; invalid subtree or incomplete batch returns typed NaN"
MAX_SIZE = 8192
MAX_DEPTH = 64


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identity(definition):
    return "cx_" + hashlib.sha256(encode(definition).encode()).hexdigest()


def atomic_write(path, text):
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf8"
    ) as f:
        tmp = Path(f.name)
        try:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def walk(node):
    pending = [(node, 0)]
    count = 0
    while pending:
        n, depth = pending.pop()
        count += 1
        if depth > MAX_DEPTH or count > MAX_SIZE:
            raise ValueError("component body exceeds structural limits")
        if not isinstance(n, list) or len(n) < 2:
            raise ValueError("malformed component node")
        yield n
        pending.extend((child, depth + 1) for child in n[2:])


def definition(body, arity, precision):
    nodes = list(walk(body))
    return {
        "body": body,
        "arity": arity,
        "precision": precision,
        "bindings": sorted({n[1] for n in nodes if n[0] == "arg"}),
        "dependencies": sorted({n[1] for n in nodes if n[0] == "call"}),
    }


def validate(m):
    if m.get("schema") != 1 or m.get("kind") != "scalar" or m.get("domain") != DOMAIN:
        raise ValueError("unsupported component schema, kind or domain")
    if m.get("runtime_dependencies") != []:
        raise ValueError("unsupported component runtime dependencies")
    defs, root = m["definitions"], m["entry"]
    if not 1 <= len(defs) <= 128 or root not in defs:
        raise ValueError("missing entry or too many definitions")
    order, pending, costs = [], set(), {}

    def visit(k, depth):
        if depth > MAX_DEPTH or k in pending or k not in defs:
            raise ValueError("cyclic, deep or incomplete dependencies")
        if k in costs:
            return
        pending.add(k)
        d = defs[k]
        p, arity = d["precision"], d["arity"]
        if (
            type(p) is not int
            or p not in (32, 64)
            or p != defs[root]["precision"]
            or type(arity) is not int
            or not 1 <= arity <= 255
        ):
            raise ValueError("unsupported precision or arity")

        # Linear size in formal-argument sizes. Substitution can duplicate arguments.
        def check(n, level):
            if level > MAX_DEPTH or not isinstance(n, list) or len(n) < 2:
                raise ValueError("invalid expression")
            tag, v, *children = n
            c = [0] * (arity + 1)
            if tag == "arg" and not children and type(v) is int and 0 <= v < arity:
                c[v + 1] = 1
            elif (
                tag == "bits"
                and not children
                and isinstance(v, str)
                and len(v) == p // 4
                and re.fullmatch("[0-9a-f]+", v)
            ):
                c[0] = 1
            elif tag == "op" and len(children) == PRIMITIVES.get(v):
                c[0] = 1
                for ch in children:
                    c = [a + b for a, b in zip(c, check(ch, level + 1))]
            elif tag == "call":
                visit(v, level + 1)
                offset, *weights = costs[v]
                if len(weights) != len(children):
                    raise ValueError("component call arity mismatch")
                c[0] = offset
                for w, ch in zip(weights, children):
                    c = [a + w * b for a, b in zip(c, check(ch, level + 1))]
            else:
                raise ValueError("unsupported component node or argument binding")
            if sum(c) > MAX_SIZE:
                raise ValueError("expanded expression too large")
            return c

        costs[k] = check(d["body"], depth)
        if d != definition(d["body"], arity, p) or identity(d) != k:
            raise ValueError("definition identity, dependencies or bindings disagree")
        pending.remove(k)
        order.append(k)

    visit(root, 0)
    depths = {}
    for k in order:
        depths[k] = 1 + max((depths[dep] for dep in defs[k]["dependencies"]), default=0)
        if depths[k] > MAX_DEPTH:
            raise ValueError("component dependency depth exceeds limit")
    if (
        len(order) != len(defs)
        or not isinstance(m["inputs"], list)
        or len(m["inputs"]) != defs[root]["arity"]
        or m["outputs"] != ["y"]
    ):
        raise ValueError("invalid closure or signature")
    if not all(isinstance(s, str) for s in m["inputs"]):
        raise ValueError("expected ordered scalar input names")
    return order


def catalog(components):
    defs, roots = {}, {}
    for component in components:
        m = component.manifest
        for k in validate(m):
            if k in defs and defs[k] != m["definitions"][k]:
                raise ValueError("conflicting component definitions")
            defs[k] = m["definitions"][k]
        roots[m["entry"]] = component
    if len(defs) > 128:
        raise ValueError("component library exceeds 128 definitions")
    return defs, roots


def lower(k, d):
    p = d["precision"]
    lines = []

    def expr(n):
        tag, v, *ch = n
        if tag == "arg":
            return f"a{v}"
        if tag == "bits":
            return f"reinterpret(Float{p}, 0x{v})"
        args = list(map(expr, ch))
        if tag == "call":
            value = f"{v}({', '.join(args)})"
        elif v == "square":
            value = f"({args[0]} * {args[0]})"
        elif v == "sqrt":
            value = f"({args[0]} >= zero({args[0]}) ? sqrt({args[0]}) : Float{p}(NaN))"
        else:
            value = f"{v}({', '.join(args)})"
        temp = f"t{len(lines)}"
        lines.append(f"    {temp} = {value}")
        lines.append(f"    isfinite({temp}) || return Float{p}(NaN)")
        return temp

    args = ", ".join(f"a{i}::Float{p}" for i in range(d["arity"]))
    result = expr(d["body"])
    return "\n".join(
        [
            f"function {k}({args})",
            *lines,
            f"    return isfinite({result}) ? {result} : Float{p}(NaN)",
            "end",
        ]
    )


class LearnedComponent:
    def __init__(self, manifest):
        try:
            validate(manifest)
        except (KeyError, TypeError, IndexError, RecursionError) as exc:
            raise ValueError("malformed component manifest") from exc
        self._json = encode(manifest)
        self._entry = manifest["entry"]
        d = manifest["definitions"][self._entry]
        self._arity = d["arity"]
        self._precision = d["precision"]
        self._source = self._generate_source()

    @classmethod
    def compose(
        cls, *, inputs, precision, body, components=(), name=None, provenance=None
    ):
        """Build an executable call tree over selected programs and scalar inputs."""
        library, roots = catalog(components)
        d = definition(body, len(inputs), precision)
        key = identity(d)
        used = {}

        def include(k):
            if k not in library:
                raise ValueError("missing called component")
            if k not in used:
                for dep in library[k]["dependencies"]:
                    include(dep)
                used[k] = library[k]

        for dep in d["dependencies"]:
            include(dep)
        lineage = {}
        for c in roots.values():
            donor = c.manifest
            for dep, record in donor.get("lineage", {}).items():
                if dep in used:
                    lineage.setdefault(dep, record)
            if c.id in used:
                lineage.setdefault(
                    c.id, {k: donor.get(k) for k in ("alias", "inputs", "provenance")}
                )
        used[key] = d
        return cls(
            {
                "schema": 1,
                "kind": "scalar",
                "domain": DOMAIN,
                "entry": key,
                "alias": name,
                "inputs": list(inputs),
                "outputs": ["y"],
                "definitions": used,
                "lineage": lineage,
                "provenance": provenance or {},
                "runtime_dependencies": [],
            }
        )

    @property
    def manifest(self):
        return json.loads(self._json)

    @property
    def id(self):
        return self._entry

    def source(self):
        return self._source

    def _generate_source(self):
        m = self.manifest
        funcs = [lower(k, m["definitions"][k]) for k in validate(m)]
        args = ", ".join(f"X[i,{j + 1}]" for j in range(self._arity))
        return "\n".join(
            [
                f"module M_{self.id}",
                *funcs,
                f"const entry = {self.id}",
                f"function batch(X::AbstractMatrix{{Float{self._precision}}})",
                f'    size(X,2) == {self._arity} || throw(DimensionMismatch("wrong component arity"))',
                f"    y = Float{self._precision}[entry({args}) for i in axes(X,1)]",
                "    all(isfinite, y) || fill!(y, eltype(X)(NaN))",
                "    return y",
                "end",
                "end",
                "",
            ]
        )

    def save(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        atomic_write(path / "component.jl", self.source())
        atomic_write(path / "component.json", self._json + "\n")

    @classmethod
    def load(cls, directory):
        path = Path(directory)
        obj = cls(json.loads((path / "component.json").read_text()))
        if (path / "component.jl").read_text() != obj.source():
            raise ValueError("component source and structured definition disagree")
        return obj

    def evaluate_julia(self, inputs):
        from ..julia_helpers import jl_array

        x = np.asarray(inputs, dtype=f"float{self._precision}")
        if x.ndim not in (1, 2) or x.shape[-1] != self._arity:
            raise ValueError("expected one sample or a samples-by-inputs matrix")
        y = np.asarray(_module(self.source()).batch(jl_array(np.atleast_2d(x)))).copy()
        return y[0] if x.ndim == 1 else y


@lru_cache(maxsize=128)
def _module(source):
    from ..julia_import import jl

    name = source.splitlines()[0].split()[1]
    return (
        getattr(jl, name) if jl.seval(f"isdefined(Main, :{name})") else jl.seval(source)
    )
