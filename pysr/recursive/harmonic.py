"""Fit shared-frequency vector outputs from a bounded scalar integer callable."""

from dataclasses import dataclass
from itertools import combinations
from operator import index

import numpy as np
from scipy.optimize import minimize_scalar


def _design(t, w):
    return np.stack((np.ones_like(t), np.cos(w * t), np.sin(w * t)), axis=-1)


def _frequency(t, y, max_frequency, grid_size):

    def loss(w):
        a = _design(t, w)
        weights = np.linalg.lstsq(a, y, rcond=None)[0]
        return np.mean((a @ weights - y) ** 2)

    grid = np.linspace(0, max_frequency, grid_size)
    losses = [loss(w) for w in grid]
    candidates = [grid[int(np.argmin(losses))]]
    for i in range(1, len(grid) - 1):
        if losses[i] <= losses[i - 1] and losses[i] < losses[i + 1]:
            candidates.append(
                minimize_scalar(
                    loss,
                    bounds=(grid[i - 1], grid[i + 1]),
                    method="bounded",
                    options={"xatol": 1e-13},
                ).x
            )
    return float(min(candidates, key=loss))


@dataclass(frozen=True)
class HarmonicModel:
    center: float
    radius: float
    frequency: float
    weights: tuple  # Per output: offset, cosine, sine in normalized coordinates.

    def __call__(self, x):
        phase = (
            (np.asarray(x, dtype=float) - self.center) / self.radius * self.frequency
        )
        features = np.stack(
            (np.ones_like(phase), np.cos(phase), np.sin(phase)), axis=-1
        )
        return features @ np.asarray(self.weights).T

    def pack(self):
        return {
            "center": self.center,
            "radius": self.radius,
            "frequency": self.frequency,
            "weights": self.weights,
        }

    @classmethod
    def unpack(cls, data):
        return cls(
            data["center"],
            data["radius"],
            data["frequency"],
            tuple(tuple(r) for r in data["weights"]),
        )


def fit_harmonic_callable(
    function,
    bounds,
    *,
    atol,
    seed=0,
    training=96,
    selection=48,
    max_frequency=25.0,
    grid_size=129,
    log=None,
):
    """Fit offset, sine and cosine terms with a shared unknown angular frequency.

    Frequency is radians per half-domain. A bounded grid and a local scalar
    minimization at each interior minimum fit frequency using training data.
    The simplest per-coordinate subset passing the absolute selection tolerance
    is retained. Return None if any coordinate fails.
    """
    lo, hi = map(index, bounds)
    if (
        any(type(v) is not int for v in (training, selection, grid_size))
        or not lo < hi
        or not np.isfinite(atol)
        or atol < 0
        or not np.isfinite(max_frequency)
        or max_frequency <= 0
        or training < 4
        or selection < 1
        or grid_size < 3
    ):
        raise ValueError("invalid harmonic fit bounds")
    rng = np.random.default_rng(seed)
    center, radius = (lo + hi) / 2, (hi - lo) / 2

    def probe(split, count):
        xs = rng.integers(lo, hi, endpoint=True, size=count)
        ys = []
        for x in xs:
            y = np.atleast_1d(np.array(function(int(x)), dtype=float, copy=True))
            if y.ndim != 1 or not y.size or not np.isfinite(y).all():
                raise ValueError("expected finite scalar or vector")
            if log:
                log({"split": split, "x": int(x), "y": y.tolist()})
            ys.append(y)
        return (xs - center) / radius, np.stack(ys)

    t, y = probe("training", training)
    v, target = probe("selection", selection)

    frequency = _frequency(t, y, max_frequency, grid_size)
    a, b = _design(t, frequency), _design(v, frequency)
    if y.shape[1] != target.shape[1]:
        raise ValueError("output width changed")
    weights = []
    for col in range(y.shape[1]):
        for subset in (s for n in range(4) for s in combinations(range(3), n)):
            w = np.zeros(3)
            if subset:
                w[list(subset)] = np.linalg.lstsq(a[:, subset], y[:, col], rcond=None)[
                    0
                ]
            if (
                np.max(np.abs(b @ w - target[:, col])) <= atol
                and np.max(np.abs(a @ w - y[:, col])) <= atol
            ):
                weights.append(tuple(w))
                break
        else:
            return None
    return HarmonicModel(center, radius, frequency, tuple(weights))
