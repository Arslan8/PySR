"""Select an affine map or an input plus a bounded affine correction."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClippedAffine:
    weights: tuple
    intercept: float
    baseline: int | None
    limits: tuple | None

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        if x.shape[-1] != len(self.weights):
            raise ValueError("unexpected input width")
        value = x @ self.weights + self.intercept
        if self.limits is not None:
            value = np.clip(value, *self.limits)
        if self.baseline is not None:
            value = value + x[..., self.baseline]
        return value


def _data(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if (
        x.ndim != 2
        or min(x.shape) < 1
        or y.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("expected finite input matrix and aligned scalar observations")
    return x, y


def fit_clipped_affine(x, y, *, validation_data):
    """Fit central slopes on training subsets and choose by maximum selection error.

    Candidate baselines are zero and each individual input coordinate. Fit
    the clipping limits from extrema of the remaining observed correction.
    Include an ordinary affine control. The method needs observations of
    both saturated tails and a full-rank unsaturated central subset.
    """
    x, y = _data(x, y)
    v, target = _data(*validation_data)
    if v.shape[1] != x.shape[1]:
        raise ValueError("selection width differs")
    design = np.column_stack((np.ones(len(x)), x))
    scale = np.max(np.abs(x), axis=0)
    order = np.argsort(
        np.max(np.abs(x) / np.where(scale > 0, scale, 1.0), axis=1), kind="stable"
    )
    sizes = sorted(
        {
            min(len(x), max(x.shape[1] + 1, len(x) // divisor))
            for divisor in (1, 2, 4, 8, 16)
        }
    )

    def candidates():
        for baseline in (None, *range(x.shape[1])):
            residual = y if baseline is None else y - x[:, baseline]
            limits = (float(residual.min()), float(residual.max()))
            for n in sizes:
                idx = order[:n]
                coef, _, rank, _ = np.linalg.lstsq(
                    design[idx], residual[idx], rcond=None
                )
                if rank != design.shape[1]:
                    continue
                args = (tuple(map(float, coef[1:])), float(coef[0]), baseline)
                if baseline is None and n == len(x):
                    yield ClippedAffine(*args, None)
                yield ClippedAffine(*args, limits)

    def score(model):
        return (
            np.max(np.abs(model(v) - target)),
            model.limits is not None,
            model.baseline is not None,
        )

    return min(candidates(), key=score, default=None)
