"""Fit piecewise linear updates of a square matrix from callable probes."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


def _mask(shape, index, conditions):
    i, j = np.ogrid[: shape[0], : shape[1]]
    masks = {
        "row<=k": i <= index,
        "col<=k": j <= index,
        "row==k": i == index,
        "col==k": j == index,
        "row==col": i == j,
        "row<col": i < j,
    }
    mask = np.ones(shape, dtype=bool)
    for condition in conditions:
        mask &= masks[condition]
    return mask


def _features(matrices):
    return np.stack([v for m in matrices for v in (m, m.T)], axis=-1)


@dataclass(frozen=True)
class MatrixUpdate:
    conditions: tuple
    inside: tuple
    outside: tuple

    def __call__(self, matrices, index):
        matrices = tuple(np.asarray(m, dtype=float) for m in matrices)
        if (
            not matrices
            or any(m.ndim != 2 or m.shape != matrices[0].shape for m in matrices)
            or matrices[0].shape[0] != matrices[0].shape[1]
            or len(matrices) * 2 != len(self.inside)
        ):
            raise ValueError("incompatible square matrix inputs")
        x = _features(matrices)
        mask = _mask(x.shape[:2], index, self.conditions)
        return np.where(mask, x @ self.inside, x @ self.outside)

    def pack(self):
        return {
            "conditions": self.conditions,
            "inside": self.inside,
            "outside": self.outside,
        }

    @classmethod
    def unpack(cls, data):
        return cls(*(tuple(data[k]) for k in ("conditions", "inside", "outside")))


def _fit_weights(x, y):
    if not len(y):
        return None
    # Prefer a sparse exact read, especially when transposition preserves a diagonal.
    if not np.any(y):
        return np.zeros(x.shape[1])
    for i in range(x.shape[1]):
        if np.array_equal(x[:, i], y):
            return np.eye(x.shape[1])[i]
    w = np.round(np.linalg.lstsq(x, y, rcond=None)[0], 12)
    return w if np.array_equal(x @ w, y) else None


def fit_matrix_update(
    function, size, operands, *, seed=0, training=12, selection=8, log=None
):
    """Search index predicates and fit weights of direct and transposed reads."""
    if any(type(v) is not int or v < 1 for v in (size, operands, training, selection)):
        raise ValueError("expected positive dimensions and budgets")
    rng = np.random.default_rng(seed)

    def probe(count, split):
        rows = []
        for _ in range(count):
            index = int(rng.integers(size))
            inputs = tuple(
                rng.integers(-16, 17, (size, size)).astype(float)
                for _ in range(operands)
            )
            y = np.array(
                function(tuple(x.copy() for x in inputs), index), dtype=float, copy=True
            )
            if y.shape != (size, size) or not np.isfinite(y).all():
                raise ValueError("expected a finite square output")
            if log:
                log(
                    {
                        "split": split,
                        "index": index,
                        "inputs": [m.tolist() for m in inputs],
                        "y": y.tolist(),
                    }
                )
            rows.append((inputs, index, y))
        return rows

    rows = probe(training, "training")
    val = probe(selection, "selection")
    x = np.stack([_features(m) for m, _, _ in rows])
    y = np.stack([r[2] for r in rows])
    predicates = ("row<=k", "col<=k", "row==k", "col==k", "row==col", "row<col")
    for n in range(3):
        for conditions in combinations(predicates, n):
            mask = np.stack([_mask((size, size), k, conditions) for _, k, _ in rows])
            a = _fit_weights(x[mask], y[mask])
            if a is None:
                continue
            b = _fit_weights(x[~mask], y[~mask]) if n else a
            if b is None:
                continue
            model = MatrixUpdate(conditions, tuple(a), tuple(b))
            if all(np.array_equal(model(m, k), expected) for m, k, expected in val):
                return model
    return None
