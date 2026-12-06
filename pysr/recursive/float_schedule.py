"""Float32 arithmetic schedules checked against frozen learned polynomials."""

import operator
from dataclasses import dataclass

import numpy as np
import sympy as sp

from .bilinear import BilinearMap
from .vector_composition import VectorComposition

OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul}


@dataclass(frozen=True)
class FloatSchedule:
    lengths: tuple
    operations: tuple
    outputs: tuple

    def __post_init__(self):
        size = sum(self.lengths)
        if not self.lengths or any(type(n) is not int or n <= 0 for n in self.lengths):
            raise ValueError("invalid input sizes")
        for op, i, j in self.operations:
            if op not in OPS or any(
                type(k) is not int or not 0 <= k < size for k in (i, j)
            ):
                raise ValueError("invalid schedule dependency")
            size += 1
        if not self.outputs or any(
            type(k) is not int or not 0 <= k < size for k in self.outputs
        ):
            raise ValueError("invalid schedule outputs")

    def evaluate(self, values):
        registers = list(values)
        if len(registers) != sum(self.lengths):
            raise ValueError("wrong register count")
        for op, i, j in self.operations:
            registers.append(OPS[op](registers[i], registers[j]))
        return [registers[i] for i in self.outputs]

    def __call__(self, *args):
        arrays = tuple(np.asarray(a, dtype=np.float32) for a in args)
        if tuple(a.shape for a in arrays) != tuple((n,) for n in self.lengths):
            raise ValueError("incompatible vector inputs")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            return np.array(self.evaluate(np.concatenate(arrays)), dtype=np.float32)

    def pack(self):
        return {
            "lengths": self.lengths,
            "operations": self.operations,
            "outputs": self.outputs,
        }

    @classmethod
    def unpack(cls, data):
        return cls(
            tuple(data["lengths"]),
            tuple(tuple(r) for r in data["operations"]),
            tuple(data["outputs"]),
        )


def _bilinear(op, a, b):
    out, p, q = op.shape
    if (len(a), len(b)) != (p, q):
        raise ValueError("learned call shape mismatch")
    result = np.zeros(out, dtype=object)
    for k, i, j, c in op.expanded_terms():
        result[k] += sp.Rational(c) * a[i] * b[j]
    return result


def matches_polynomial(schedule, model):
    """Test exact polynomial equality in real arithmetic, separately from rounding."""
    if len(schedule.lengths) != 2:
        return False
    if isinstance(model, BilinearMap) and model.shape[1:] != schedule.lengths:
        return False
    symbols = sp.symbols(f"x:{sum(schedule.lengths)}")
    a, b = np.split(np.asarray(symbols, dtype=object), [schedule.lengths[0]])
    if isinstance(model, BilinearMap):
        learned = _bilinear(model, a, b)
    elif isinstance(model, VectorComposition):
        if tuple(model.lengths) != schedule.lengths:
            return False
        library = dict(model.library)

        def visit(node):
            if node.kind == "slice":
                slot, start, width = map(int, node.value.split(":"))
                return (a, b)[slot][start : start + width]
            left, right = map(visit, node.children)
            if node.kind == "learned":
                return _bilinear(library[node.value], left, right)
            if node.kind == "primitive" and node.value == "*":
                return left * right
            raise ValueError("unsupported polynomial node")

        learned = sum(sp.Rational(c) * visit(node) for c, node in model.terms)
    else:
        raise TypeError("expected a frozen bilinear or vector composition model")
    scheduled = schedule.evaluate(symbols)
    return len(learned) == len(scheduled) and all(
        sp.expand(p - q) == 0 for p, q in zip(learned, scheduled)
    )
