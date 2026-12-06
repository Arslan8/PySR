"""Bounded rational symbolic regression for finite scalar observations."""

from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import comb

import numpy as np


def _basis(x, terms):
    return np.column_stack([np.prod(x[:, term], axis=1) for term in terms])


@dataclass
class RationalMap:
    numerator: list
    denominator: list

    def __call__(self, x):
        x = np.asarray(x, dtype=float)

        def polynomial(terms):
            return _basis(x, [tuple(t) for t, c in terms]) @ [c for t, c in terms]

        with np.errstate(divide="ignore", invalid="ignore"):
            return polynomial(self.numerator) / polynomial(self.denominator)


def fit_rational(x, y, *, validation_data, max_degree=2, max_terms=128):
    """Fit equal maximum numerator/denominator degrees by scaled total least squares.

    Enumerate all monomials through each degree. Threshold normalized
    coefficients at 1e-11 of the largest. Select by maximum validation error.
    max_terms bounds the combined number of candidate coefficients per degree.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    v, target = (np.asarray(a, dtype=float) for a in validation_data)
    if (
        x.ndim != 2
        or min(x.shape) < 1
        or y.shape != (len(x),)
        or v.ndim != 2
        or not len(v)
        or v.shape[1] != x.shape[1]
        or target.shape != (len(v),)
        or not all(np.isfinite(a).all() for a in (x, y, v, target))
    ):
        raise ValueError("expected aligned finite training and selection observations")
    if (
        type(max_degree) is not int
        or max_degree < 0
        or type(max_terms) is not int
        or max_terms < 2
    ):
        raise ValueError("invalid rational search bounds")
    best = None
    for degree in range(max_degree + 1):
        count = comb(x.shape[1] + degree, degree)
        if 2 * count > min(max_terms, len(x)):
            break
        terms = [
            t
            for d in range(degree + 1)
            for t in combinations_with_replacement(range(x.shape[1]), d)
        ]
        basis = _basis(x, terms)
        matrix = np.column_stack((basis, -y[:, None] * basis))
        scales = np.linalg.norm(matrix, axis=0)
        normalized = matrix / np.where(scales > 0, scales, 1.0)
        _, _, vt = np.linalg.svd(normalized, full_matrices=False)
        weights = vt[-1].copy()
        weights[np.abs(weights) < 1e-11 * np.max(np.abs(weights))] = 0.0
        weights /= np.where(scales > 0, scales, 1.0)
        denom = weights[count:]
        if not np.any(denom):
            continue
        weights /= denom[np.argmax(np.abs(denom))]

        def sparse(w, terms):
            return [(list(t), float(c)) for t, c in zip(terms, w) if c] or [([], 0.0)]

        model = RationalMap(
            sparse(weights[:count], terms), sparse(weights[count:], terms)
        )
        if not np.isfinite(model(x)).all():
            continue
        error = float(np.max(np.abs(model(v) - target)))
        if np.isfinite(error) and (best is None or error < best[0]):
            best = error, model
    return best[1] if best is not None else None
