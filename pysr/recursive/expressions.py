"""Immutable scalar expressions. No string evaluation or algebraic simplification."""

from __future__ import annotations

import hashlib
import json
import operator
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

COMMON_PRIMITIVES = {
    "+": (2, operator.add),
    "-": (2, operator.sub),
    "*": (2, operator.mul),
    "/": (2, operator.truediv),
    "abs": (1, abs),
}


def _where_positive(test, yes, no):
    # Like every scalar primitive, require all evaluated arguments to be finite.
    valid = np.isfinite(test) & np.isfinite(yes) & np.isfinite(no)
    return np.where(
        valid, np.where(test > 0, yes, no), np.result_type(test, yes, no).type(np.nan)
    )


INFIX = frozenset(("+", "-", "*", "/"))


def _atan2(y, x):
    return np.where(
        np.isfinite(y) & np.isfinite(x) & ((x != 0) | (y != 0)),
        np.arctan2(y, x),
        np.nan,
    )


PRIMITIVES = COMMON_PRIMITIVES | {
    "where_positive": (3, _where_positive),
    "atan2": (2, _atan2),
}


def _reduce_last(fn):
    def reduce(x):
        return fn(x, axis=-1, keepdims=True)

    return reduce


def _rank(x):
    from scipy.stats import rankdata

    return rankdata(x, axis=-1, method="average")


VECTOR_OPS = {
    "rank": (1, _rank),
    "mean": (1, _reduce_last(np.mean)),
    "sum": (1, _reduce_last(np.sum)),
    "sqrt": (1, np.sqrt),
}


TENSOR_PRIMITIVES = COMMON_PRIMITIVES | VECTOR_OPS
ALL_PRIMITIVES = PRIMITIVES | VECTOR_OPS


@dataclass(frozen=True)
class Node:
    kind: str
    value: str | int
    children: tuple[Node, ...] = ()

    def pack(self):
        return [self.kind, self.value, [c.pack() for c in self.children]]

    @classmethod
    def unpack(cls, data):
        kind, value, children = data
        return cls(kind, value, tuple(cls.unpack(c) for c in children))

    @property
    def key(self):
        return hashlib.sha256(json.dumps(self.pack()).encode()).hexdigest()

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()


def constant(value, precision):
    value = np.dtype(f"float{precision}").type(value)
    if not np.isfinite(value):
        raise ValueError("nonfinite literal")
    return Node("constant", f"{precision}:{float(value).hex()}")


def literal(n):
    return float.fromhex(n.value.split(":")[1])


def _node_cost(t):
    if t.kind == "indexed":
        from .indexed import IndexedOperator

        op = IndexedOperator.decode(t.value)
        return (
            1
            + sum(map(len, op.layout.operands))
            + op.layout.output_rank
            + int(op.layout.reduce_axis)
        )
    return 1 + (int(t.value.split(":")[0]) // 32 if t.kind == "constant" else 0)


def cost(n):
    return sum(map(_node_cost, n.walk()))


def abstract(n):
    variables = {}

    def visit(t):
        if t.kind == "variable":
            return Node("argument", variables.setdefault(t.value, len(variables)))
        return Node(t.kind, t.value, tuple(map(visit, t.children)))

    return visit(n), tuple(variables)


def validate(n, primitives, library, *, slots=None, features=None, precision=64):
    used = set()
    for t in n.walk():
        if t.kind in ("variable", "argument"):
            limit = slots if t.kind == "argument" else features
            if limit is None or type(t.value) is not int or not 0 <= t.value < limit:
                raise ValueError("unbound leaf")
            if t.kind == "argument":
                used.add(t.value)
            arity = 0
        elif t.kind == "constant":
            if constant(literal(t), precision) != t:
                raise ValueError("invalid or mistyped literal")
            arity = 0
        elif t.kind == "indexed" and "indexed" in primitives:
            from .indexed import IndexedOperator

            IndexedOperator.decode(t.value)
            arity = 2
        elif (
            t.kind == "primitive"
            and t.value in primitives
            and t.value in ALL_PRIMITIVES
        ):
            arity = ALL_PRIMITIVES[t.value][0]
        elif t.kind == "learned" and t.value in library:
            arity = library[t.value].arity
        else:
            raise ValueError(f"unknown expression node {t.kind} {t.value}")
        if len(t.children) != arity:
            raise ValueError("wrong arity")
    if slots is not None and used != set(range(slots)):
        raise ValueError("unused formal argument")


class Definition(NamedTuple):
    name: str
    body: Node
    arity: int
    dependencies: tuple[str, ...]
    depth: int
    definition_cost: int
    # Linear form: structural overhead, multiplicity of each argument after expansion.
    overhead: int
    multiplicity: tuple[int, ...]
    precision: int

    @property
    def expanded_size(self):
        return self.overhead + sum(self.multiplicity)


def size(n, library, arguments=()):
    if n.kind == "argument":
        return arguments[n.value]
    child_sizes = [size(c, library, arguments) for c in n.children]
    if n.kind == "learned":
        d = library[n.value]
        return d.overhead + sum(m * s for m, s in zip(d.multiplicity, child_sizes))
    return 1 + sum(child_sizes)


def definition(body, arity, library, primitives, precision):
    validate(body, primitives, library, slots=arity, precision=precision)
    deps = tuple(sorted({t.value for t in body.walk() if t.kind == "learned"}))
    overhead = size(body, library, [0] * arity)
    multiplicity = tuple(
        size(body, library, [int(i == j) for i in range(arity)]) - overhead
        for j in range(arity)
    )
    name = f"rd{precision}_{body.key[:32]}"
    return Definition(
        name,
        body,
        arity,
        deps,
        1 + max((library[k].depth for k in deps), default=0),
        1 + arity + cost(body),
        overhead,
        multiplicity,
        precision,
    )


def expand(n, library, limit):
    if size(n, library) > limit:
        raise ValueError("expanded expression exceeds limit")

    def visit(t, args):
        if t.kind == "argument":
            return args[t.value]
        children = tuple(visit(c, args) for c in t.children)
        if t.kind == "learned":
            return visit(library[t.value].body, children)
        return Node(t.kind, t.value, children)

    return visit(n, ())


def compress(n, d):
    bindings = {}

    def match(pattern, tree):
        if pattern.kind == "argument":
            return bindings.setdefault(pattern.value, tree) == tree
        return (
            pattern.kind == tree.kind
            and pattern.value == tree.value
            and len(pattern.children) == len(tree.children)
            and all(match(a, b) for a, b in zip(pattern.children, tree.children))
        )

    if match(d.body, n):
        return Node("learned", d.name, tuple(bindings[i] for i in range(d.arity)))
    return Node(n.kind, n.value, tuple(compress(c, d) for c in n.children))


def dependencies(models, library):
    used = set()

    def add(name):
        if name not in used:
            used.add(name)
            for dep in library[name].dependencies:
                add(dep)

    for model in models:
        for n in model.walk():
            if n.kind == "learned":
                add(n.value)
    return used


def description_length(models, library):
    return sum(map(cost, models)) + sum(
        library[k].definition_cost for k in dependencies(models, library)
    )


def interpret(n, library, variable, cast, apply, args=()):
    if n.kind == "argument":
        return args[n.value]
    if n.kind == "variable":
        return variable(n.value)
    if n.kind == "constant":
        return cast(literal(n))
    children = tuple(
        interpret(c, library, variable, cast, apply, args) for c in n.children
    )
    if n.kind == "learned":
        return interpret(
            library[n.value].body, library, variable, cast, apply, children
        )
    return apply(n.value, children)


def evaluate(n, X, library):
    def apply(op, args):
        result = PRIMITIVES[op][1](*args)
        return np.where(np.isfinite(result), result, X.dtype.type(np.nan))

    with np.errstate(all="ignore"):
        values = interpret(n, library, lambda i: X[:, i], X.dtype.type, apply)
    return np.broadcast_to(values, (len(X),))


def render(n, *, julia=False, aliases=None, min_precedence=0):
    if n.kind == "variable":
        return f"x{n.value}"
    if n.kind == "argument":
        return f"a{n.value}"
    if n.kind == "constant":
        value = repr(literal(n))
        if julia and n.value.startswith("32:"):
            return value.replace("e", "f") if "e" in value else value + "f0"
        return value
    if aliases is not None and n.kind == "primitive" and n.value in INFIX:
        # Left-associative infix syntax must preserve the actual floating-point tree.
        precedence = 1 if n.value in ("+", "-") else 2
        left = render(n.children[0], aliases=aliases, min_precedence=precedence)
        right = render(n.children[1], aliases=aliases, min_precedence=precedence + 1)
        expr = f"{left} {n.value} {right}"
        return f"({expr})" if precedence < min_precedence else expr
    args = [render(c, julia=julia, aliases=aliases) for c in n.children]
    if n.kind == "indexed":
        from .indexed import IndexedOperator

        return "(" + IndexedOperator.decode(n.value).equation(args) + ")"
    if n.kind == "primitive" and n.value in INFIX:
        return f"({args[0]} {n.value} {args[1]})"
    name = aliases[n.value] if aliases is not None and n.kind == "learned" else n.value
    return f"{name}({', '.join(args)})"
