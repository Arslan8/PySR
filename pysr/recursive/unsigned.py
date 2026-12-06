"""Identify unary integer maps using live positive-word probes."""

from dataclasses import dataclass
from operator import index
from random import Random


@dataclass(frozen=True)
class UnsignedMap:
    bits: int
    operation: str
    coefficient: int
    offset: int = 0

    def __post_init__(self):
        if type(self.bits) is not int or not 1 <= self.bits <= 64:
            raise ValueError("invalid word width")
        if self.operation not in ("affine", "divide", "reciprocal"):
            raise ValueError("unknown unsigned operation")
        if not all(
            type(v) is int and 0 <= v < 1 << self.bits
            for v in (self.coefficient, self.offset)
        ):
            raise ValueError("constant outside word range")
        if (
            self.operation != "affine"
            and self.offset
            or self.operation == "divide"
            and not self.coefficient
        ):
            raise ValueError("invalid quotient parameters")

    def equation(self):
        if self.operation == "divide":
            return f"x // {self.coefficient}"
        if self.operation == "reciprocal":
            return f"{self.coefficient} // x"
        term = f"{self.coefficient} * x"
        if self.offset:
            term += f" + {self.offset}"
        return f"({term}) mod 2^{self.bits}"

    def __call__(self, x):
        x = index(x)
        if not 0 < x < 1 << self.bits:
            raise ValueError("input outside positive word domain")
        if self.operation == "affine":
            return (self.coefficient * x + self.offset) % (1 << self.bits)
        if self.operation == "divide":
            return x // self.coefficient
        return self.coefficient // x


def fit_unsigned_callable(function, *, bits=32, seed=0, selection_calls=48, log=None):
    """Fit modular affine and integer-quotient hypotheses on positive words.

    Probe the first quotient change to identify a possible divisor. Reject
    every candidate disagreeing with any observation or fresh selection probe.
    """
    if (
        type(bits) is not int
        or not 2 <= bits <= 64
        or type(selection_calls) is not int
        or selection_calls < 1
    ):
        raise ValueError("invalid probe configuration")
    limit = (1 << bits) - 1
    observed = {}

    def query(x, split):
        if x not in observed:
            y = index(function(x))
            if not 0 <= y <= limit:
                raise ValueError("output outside unsigned word")
            observed[x] = y
            if log is not None:
                log({"split": split, "x": x, "y": y})
        return observed[x]

    one = query(1, "fit")
    slope = (query(2, "fit") - one) & limit
    models = [
        UnsignedMap(bits, "affine", slope, (one - slope) & limit),
        UnsignedMap(bits, "reciprocal", one),
    ]
    if one == 0 and query(limit, "fit") > 0:
        lo, hi = 1, limit
        while hi - lo > 1:
            mid = (hi + lo) // 2
            if query(mid, "fit") > 0:
                hi = mid
            else:
                lo = mid
        models.append(UnsignedMap(bits, "divide", hi))
    rng = Random(seed)
    for bit in range(bits):
        for dx in (-1, 0, 1):
            x = (1 << bit) + dx
            if 1 <= x <= limit:
                query(x, "selection")
    for _ in range(selection_calls):
        query(rng.randint(1, limit), "selection")
    return next(
        (op for op in models if all(op(x) == y for x, y in observed.items())), None
    )
