"""Recover fixed-size bilinear maps by querying a pure two-buffer callable."""

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class BilinearMap:
    shape: tuple[int, int, int]  # output, left input, right input
    terms: tuple  # (out, left, right, coefficient)
    calls: tuple = ()  # (out start, left start, right start, sign, map)

    def __call__(self, a, b):
        out, left, right = self.shape
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if a.shape != (left,) or b.shape != (right,):
            raise ValueError("incompatible buffer lengths")
        y = np.zeros(out)
        for k, i, j, c in self.terms:
            y[k] += c * a[i] * b[j]
        for k, i, j, sign, op in self.calls:
            m, p, q = op.shape
            y[k : k + m] += sign * op(a[i : i + p], b[j : j + q])
        return y

    def pack(self):
        return {
            "shape": list(self.shape),
            "terms": list(self.terms),
            "calls": [[k, i, j, s, op.pack()] for k, i, j, s, op in self.calls],
        }

    @classmethod
    def unpack(cls, data):
        return cls(
            tuple(data["shape"]),
            tuple(tuple(t) for t in data["terms"]),
            tuple((k, i, j, s, cls.unpack(op)) for k, i, j, s, op in data["calls"]),
        )

    def expanded_terms(self):
        terms = list(self.terms)
        for k, i, j, sign, op in self.calls:
            terms.extend(
                (k + x, i + y, j + z, sign * c) for x, y, z, c in op.expanded_terms()
            )
        return tuple(terms)


def _reuse(shape, terms, library):
    calls = []
    for op in sorted(library, key=lambda x: -len(x.expanded_terms())):
        body = op.expanded_terms()
        if len(body) < 2:
            continue
        offsets = (range(n - m + 1) for n, m in zip(shape, op.shape))
        for k, i, j in product(*offsets):
            for sign in (1, -1):
                bound = {(k + x, i + y, j + z): sign * c for x, y, z, c in body}
                if all(terms.get(key) == value for key, value in bound.items()):
                    calls.append((k, i, j, sign, op))
                    for key in bound:
                        del terms[key]
    return BilinearMap(
        shape, tuple((*key, c) for key, c in terms.items()), tuple(calls)
    )


def fit_bilinear_callable(
    function,
    operand_lengths,
    *,
    library=(),
    validation_calls=16,
    random_state=0,
    log=None,
):
    """Measure coefficients on basis pairs and check dense mixtures independently.

    The bounded family contains sums of pairwise products with fixed coefficients.
    Return None when the candidate disagrees on the integer validation probes.
    """
    p, q = operand_lengths
    if (
        any(type(n) is not int or n < 1 for n in (p, q, validation_calls))
        or p * q > 4096
    ):
        raise ValueError("invalid call bounds")

    def query(a, b, split):
        y = np.atleast_1d(np.asarray(function(a.copy(), b.copy()), dtype=float))
        if y.ndim != 1 or not y.size or not np.isfinite(y).all():
            raise ValueError("expected finite scalar or vector output")
        if log is not None:
            log({"split": split, "a": a.tolist(), "b": b.tolist(), "y": y.tolist()})
        return y

    left, right = np.zeros(p), np.zeros(q)
    terms = {}
    output = None
    for i, j in product(range(p), range(q)):
        left[i] = right[j] = 1.0
        y = query(left, right, "basis")
        left[i] = right[j] = 0.0
        if output is not None and y.size != output:
            raise ValueError("output length changed")
        output = y.size
        for k in np.flatnonzero(y):
            terms[int(k), i, j] = float(y[k])
    model = _reuse((output, p, q), terms, library)
    rng = np.random.default_rng(random_state)
    for _ in range(validation_calls):
        a, b = (rng.integers(-4, 5, n).astype(float) for n in (p, q))
        if not np.array_equal(model(a, b), query(a, b, "validation")):
            return None
    return model
