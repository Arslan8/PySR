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


def _float32_linear(features, weights, policy):
    terms = [(features[..., i], np.float32(w)) for i, w in enumerate(weights) if w != 0]
    if not terms:
        return np.zeros(features.shape[:-1], dtype=np.float32)

    def scaled(value, coefficient):
        return value if coefficient == 1 else value * coefficient

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if policy == "factor" and all(w == terms[0][1] for _, w in terms):
            result = terms[0][0]
            for value, _ in terms[1:]:
                result = result + value
            return scaled(result, terms[0][1])
        result = scaled(*terms[0])
        for value, w in terms[1:]:
            result = result + scaled(value, w)
    return result


@dataclass(frozen=True)
class Float32MatrixUpdate:
    base: MatrixUpdate
    exclude: str | None
    inside_policy: str
    outside_policy: str

    def __call__(self, matrices, index):
        if self.inside_policy not in (
            "termwise",
            "factor",
        ) or self.outside_policy not in ("termwise", "factor"):
            raise ValueError("unknown arithmetic policy")
        mats = tuple(np.asarray(m, dtype=np.float32) for m in matrices)
        if (
            not mats
            or len(mats) * 2 != len(self.base.inside)
            or any(
                m.ndim != 2 or m.shape[0] != m.shape[1] or m.shape != mats[0].shape
                for m in mats
            )
        ):
            raise ValueError("incompatible square matrix inputs")
        mask = _mask(mats[0].shape, index, self.base.conditions)
        if self.exclude is not None:
            mask &= ~_mask(mats[0].shape, index, (self.exclude,))
        features = _features(mats)
        return np.where(
            mask,
            _float32_linear(features, self.base.inside, self.inside_policy),
            _float32_linear(features, self.base.outside, self.outside_policy),
        )

    def pack(self):
        return {
            "base": self.base.pack(),
            "exclude": self.exclude,
            "inside_policy": self.inside_policy,
            "outside_policy": self.outside_policy,
        }

    @classmethod
    def unpack(cls, data):
        return cls(
            MatrixUpdate.unpack(data["base"]),
            data["exclude"],
            data["inside_policy"],
            data["outside_policy"],
        )


def refine_float32_update(function, base, size, *, seed=0, probes=16, log=None):
    """Choose Float32 grouping and an optional excluded index predicate by exact bit agreement.

    Only finite inputs are generated. Outputs retain overflow infinities and
    signed zeros. Log values as uint32 words for lossless JSON serialization.
    """
    if type(size) is not int or size < 1 or type(probes) is not int or probes < 2:
        raise ValueError("invalid refinement bounds")
    rng = np.random.default_rng(seed)
    info = np.finfo(np.float32)
    values = np.array(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            info.max,
            -info.max,
            info.tiny,
            -info.tiny,
            info.smallest_subnormal,
            -info.smallest_subnormal,
        ],
        dtype=np.float32,
    )
    models = [
        Float32MatrixUpdate(base, exclude, a, b)
        for exclude in (
            None,
            "row==col",
            "row<col",
            "row==k",
            "col==k",
            "row<=k",
            "col<=k",
        )
        for a in ("termwise", "factor")
        for b in ("termwise", "factor")
    ]
    for split in ("fit", "selection"):
        for j in range(probes):
            k = size - 1 if j == 0 else int(rng.integers(size))
            mats = tuple(
                rng.choice(values, (size, size)) for _ in range(len(base.inside) // 2)
            )
            y = np.asarray(function(tuple(m.copy() for m in mats), k))
            if y.dtype != np.float32 or y.shape != (size, size):
                raise ValueError("expected native Float32 square output")
            words = y.view(np.uint32)
            if log:
                log(
                    {
                        "split": split,
                        "index": k,
                        "inputs_u32": [m.view(np.uint32).tolist() for m in mats],
                        "y_u32": words.tolist(),
                    }
                )
            models = [
                m for m in models if np.array_equal(m(mats, k).view(np.uint32), words)
            ]
            if not models:
                return None
        models = models[:1]
    return models[0]
