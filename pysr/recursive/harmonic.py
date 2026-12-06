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


@dataclass(frozen=True)
class RoundedPhaseModel:
    """Quadrature pair with a float32 input conversion followed by a float64 phase."""

    input_scale: float
    angular_scale: float
    cosine: tuple
    sine: tuple

    def __call__(self, x):
        coordinate = np.asarray(x, dtype=np.float32) * np.float32(self.input_scale)
        phase = np.asarray(coordinate, dtype=np.float64) * self.angular_scale
        return (
            np.cos(phase)[..., None] * self.cosine
            + np.sin(phase)[..., None] * self.sine
        )

    def pack(self):
        return {
            "input_scale": self.input_scale,
            "angular_scale": self.angular_scale,
            "cosine": self.cosine,
            "sine": self.sine,
        }

    @classmethod
    def unpack(cls, data):
        return cls(
            data["input_scale"],
            data["angular_scale"],
            tuple(data["cosine"]),
            tuple(data["sine"]),
        )


def fit_rounded_quadrature(function, baseline, xs, selection):
    """Refine an origin-centered quadrature-pair fit using numerical queries.

    Test decimal input unit scales under binary32 rounding. The baseline supplies
    cosine/sine channel identities and signs. Equal-amplitude quadrature and
    unwrapped training phases strictly inside (-pi, pi) are model assumptions.
    Keep the ordinary harmonic model if validation fails to favor a refinement.
    """
    weights = np.asarray(baseline.weights)
    ci = np.flatnonzero(weights[:, 1])
    si = np.flatnonzero(weights[:, 2])
    if (
        baseline.center
        or np.any(weights[:, 0])
        or len(ci) != 1
        or len(si) != 1
        or ci[0] == si[0]
    ):
        return baseline
    i, j = ci[0], si[0]
    xs = np.asarray(xs)
    selection = np.asarray(selection)
    if (
        xs.ndim != 1
        or selection.ndim != 1
        or xs.size < 2
        or not np.any(xs)
        or not selection.size
    ):
        raise ValueError("expected nonzero training coordinates and a selection set")
    if xs.dtype.kind not in "iu" or selection.dtype.kind not in "iu":
        raise ValueError("expected integer coordinates")
    y = np.stack([function(int(x)) for x in xs])
    target = np.stack([function(int(x)) for x in selection])
    c = np.asarray(function(0), dtype=float)
    if (
        c.shape != weights[:, 0].shape
        or y.shape != (len(xs), len(c))
        or target.shape != (len(selection), len(c))
    ):
        raise ValueError("inconsistent quadrature output dimensions")
    if not all(np.isfinite(values).all() for values in (c, y, target)):
        raise ValueError("expected finite outputs")
    s = np.zeros_like(c)
    s[j] = np.copysign(abs(c[i]), weights[j, 2])
    if not c[i] or not s[j]:
        return baseline
    theta = np.arctan2(y[:, j] / s[j], y[:, i] / c[i])
    best = baseline
    loss = np.max(np.abs(best(selection) - target))
    for power in range(-12, 4):
        scale = np.float32(10.0**power)
        coordinate = (xs.astype(np.float32) * scale).astype(float)
        nz = coordinate != 0
        angular = float(np.median(theta[nz] / coordinate[nz]))
        model = RoundedPhaseModel(float(scale), angular, tuple(c), tuple(s))
        err = np.max(np.abs(model(selection) - target))
        if err < loss:
            best, loss = model, err
    return best
