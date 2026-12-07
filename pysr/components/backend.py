"""Exchange with the default SymbolicRegression.jl numeric node representation."""

import operator
import re
import struct
from functools import partial

import numpy as np
import sympy

from ..expression_specs import ExpressionSpec
from ..julia_import import jl
from .program import (
    PRIMITIVES,
    LearnedComponent,
    catalog,
    lower,
)


def symbolic(defs, key, *args):
    def evaluate(n):
        tag, v, *children = n
        if tag == "arg":
            return args[v]
        if tag == "bits":
            fmt = ">f" if defs[key]["precision"] == 32 else ">d"
            return sympy.Float(struct.unpack(fmt, bytes.fromhex(v))[0])
        xs = list(map(evaluate, children))
        if tag == "call":
            return symbolic(defs, v, *xs)
        return {
            "+": operator.add,
            "-": operator.sub,
            "*": operator.mul,
            "/": operator.truediv,
            "sqrt": sympy.sqrt,
            "square": lambda x: x * x,
            "abs": sympy.Abs,
        }[v](*xs)

    return evaluate(defs[key]["body"])


def mappings(components):
    defs, roots = catalog(components)
    return {k: partial(symbolic, defs, k) for k in roots}


def source(components):
    defs, _ = catalog(components)
    return "\n".join(lower(k, d) for k, d in defs.items())


def missing_bindings(defs):
    missing = []
    for k in defs:
        # IDs are validated hashes. Keep the originating function binding so
        # another callable occupying a generated name cannot silently take over.
        marker = f"_pysr_owner_{k}"
        if jl.seval(f"isdefined(Main, :{k}) || isdefined(Main, :{marker})"):
            if not jl.seval(
                f"isdefined(Main, :{marker}) && isdefined(Main, :{k}) && {marker} === {k}"
            ):
                raise ValueError(f"Julia name conflicts with imported component {k}")
        else:
            missing.append(k)
    return missing


def install(components):
    defs, _ = catalog(components)
    for k in missing_bindings(defs):
        jl.seval(lower(k, defs[k]))
        jl.seval(f"const _pysr_owner_{k} = {k}")


def workers(components, addprocs):
    factory = jl.seval("""begin
        import Distributed
        (original, source) -> function(n; kwargs...)
            ps = something(original, Distributed.addprocs)(n; kwargs...)
            try
                Distributed.remotecall_eval(Main, ps, Meta.parseall(source))
            catch
                Distributed.rmprocs(ps...)
                rethrow()
            end
            ps
        end
    end""")
    return factory(addprocs, source(components))


def compatible(model):
    if (
        type(model.expression_spec_) is not ExpressionSpec
        or model.type_spec is not None
        or model.precision not in (32, 64)
        or model.turbo
        or model.bumper
    ):
        raise ValueError(
            "components require default scalar Float32/Float64 expressions without turbo or bumper"
        )


def prepare(model, components, X, y):
    items = tuple(components)
    if items:
        compatible(model)
        if (
            model.warm_start
            or np.iscomplexobj(X)
            or np.iscomplexobj(y)
            or np.ndim(y) != 1
        ):
            raise ValueError(
                "component import requires a fresh real single-output search"
            )
        defs, roots = catalog(items)
        for ops in model._operators_from_params().values():
            for op in ops:
                if any(re.search(r"\b" + k + r"\b", op) for k in defs):
                    raise ValueError(
                        "component name conflicts with configured operator"
                    )
        if defs.keys() & (model.extra_sympy_mappings or {}).keys():
            raise ValueError("component name conflicts with custom mapping")
        for d in defs.values():
            if d["precision"] != model.precision:
                raise ValueError("incompatible component precision")
        missing_bindings(defs)
        return tuple(roots.values())
    if model.warm_start and getattr(model, "_fit_components", ()):
        raise ValueError("start a fresh search to change the component vocabulary")
    return ()


def export(model, name, index):
    compatible(model)
    row = model.get_best(index)
    if model.nout_ != 1:
        raise ValueError("multi-output components are unsupported")
    p = model.precision
    de = jl.SymbolicRegression.InterfaceDynamicExpressionsModule.DE
    if getattr(model, "julia_state_stream_", None) is None:
        raise ValueError(
            "component export requires the fitted backend tree, unavailable from equations alone"
        )
    node = de.get_tree(model.julia_state_[1].members[int(row["complexity"]) - 1].tree)
    if str(jl.seval("n -> eltype(n)")(node)) != f"Float{p}":
        raise ValueError("unexpected backend scalar type")
    ops = model.julia_options_.operators.ops
    library, _ = catalog(getattr(model, "_fit_components", ()))
    names = list(
        map(str, getattr(model, "_component_input_names", model.feature_names_in_))
    )
    slots = np.arange(len(names))
    if model.selection_mask_ is not None:
        if len(names) != len(model.selection_mask_):
            raise ValueError("original feature signature unavailable")
        slots = slots[model.selection_mask_]
    known = jl.seval("""f -> f === (+) ? "+" : f === (-) ? "-" : f === (*) ? "*" :
         f === (/) ? "/" : f === abs ? "abs" : f === SymbolicRegression.square ? "square" :
         f === parentmodule(SymbolicRegression.square).safe_sqrt ? "sqrt" : "" """)
    bits = jl.seval(f"n -> string(reinterpret(UInt{p}, n.val); base=16, pad={p // 4})")

    def copy(n):
        deg = int(n.degree)
        if deg == 0:
            if n.constant:
                return ["bits", str(bits(n))]
            return ["arg", int(slots[int(n.feature) - 1])]
        fn = ops[deg - 1][int(n.op) - 1]
        op = str(known(fn))
        if op in PRIMITIVES and PRIMITIVES[op] == deg:
            tag = "op"
        else:
            op = str(jl.Base.nameof(fn))
            if op not in library:
                raise ValueError(f"no portable definition for {op}/{deg}")
            tag = "call"
        return [tag, op, *(copy(de.get_child(n, j + 1)) for j in range(deg))]

    from .. import __version__

    stats = {
        k: float(row[k]) if k in row and np.isfinite(row[k]) else None
        for k in ("loss", "score", "complexity")
    }
    return LearnedComponent.compose(
        name=name,
        inputs=names,
        precision=p,
        body=copy(node),
        components=getattr(model, "_fit_components", ()),
        provenance={
            "pysr": str(__version__),
            "julia": str(jl.VERSION),
            "backend": str(jl.seval("pkgversion(SymbolicRegression)")),
            "run_id": model.run_id_,
            "equation_index": int(row.name),
            "statistics": stats,
            "evaluations": None,
            "search_seed": int(model.random_state)
            if isinstance(model.random_state, (int, np.integer))
            else None,
        },
    )
