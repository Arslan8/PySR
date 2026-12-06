"""Fit sparse products of one-dimensional periodic operators to vector outputs."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .harmonic import _design, _frequency


@dataclass(frozen=True)
class HarmonicProduct:
    frequencies: tuple
    terms: tuple  # Each output is a sum of (coefficient, basis-index tuple).

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        if x.shape[-1:] != (len(self.frequencies),):
            raise ValueError("wrong input dimension")
        features = [_design(x[..., i], w) for i, w in enumerate(self.frequencies)]

        def evaluate(terms):
            y = np.zeros(x.shape[:-1])
            for c, indices in terms:
                value = c
                for i, index in enumerate(indices):
                    if index:
                        value = value * features[i][..., index]
                y += value
            return y

        return np.stack([evaluate(row) for row in self.terms], axis=-1)

    def equations(self, names):
        """Readable per-coordinate formulas with displayed frequencies rounded."""
        if len(names) != len(self.frequencies):
            raise ValueError("wrong number of argument names")
        equations = []
        for row in self.terms:
            parts = []
            for c, indices in row:
                factors = []
                for name, w, k in zip(names, self.frequencies, indices):
                    if k:
                        phase = name if f"{w:.6g}" == "1" else f"{w:.6g}*{name}"
                        factors.append(f"{('cos', 'sin')[k - 1]}({phase})")
                if abs(c) != 1 or not factors:
                    factors.insert(0, f"{abs(c):.8g}")
                sign = (" - " if c < 0 else " + ") if parts else ("-" if c < 0 else "")
                parts.append(sign + "*".join(factors))
            equations.append("".join(parts) or "0")
        return equations

    def pack(self):
        return {"frequencies": self.frequencies, "terms": self.terms}

    @classmethod
    def unpack(cls, data):
        return cls(
            tuple(data["frequencies"]),
            tuple(tuple((c, tuple(ids)) for c, ids in row) for row in data["terms"]),
        )


def fit_harmonic_product(
    function,
    bounds,
    *,
    atol,
    seed=0,
    training=160,
    selection=64,
    max_frequency=4.0,
    log=None,
):
    """Estimate one frequency per input on axis probes, then fit their interactions.

    Bounds are real native input units. The frequency budget uses radians per
    input unit. Products choose one of 1, cos(w*x), sin(w*x) per input axis.
    """
    bounds = np.asarray(bounds, dtype=float)
    if (
        bounds.ndim != 2
        or bounds.shape[1] != 2
        or not 1 <= len(bounds) <= 4
        or not np.isfinite(bounds).all()
        or not np.all(bounds[:, 0] < bounds[:, 1])
        or type(training) is not int
        or training < 3 ** len(bounds)
        or type(selection) is not int
        or selection < 1
        or not np.isfinite(max_frequency)
        or max_frequency <= 0
        or not np.isfinite(atol)
        or atol < 0
    ):
        raise ValueError("invalid search bounds")
    rng = np.random.default_rng(seed)
    lo, hi = bounds.T

    def probe(x, split):
        y = np.atleast_1d(np.asarray(function(x.copy()), dtype=float)).copy()
        if y.ndim != 1 or not y.size or not np.isfinite(y).all():
            raise ValueError("expected finite scalar or vector")
        if log:
            log({"split": split, "x": x.tolist(), "y": y.tolist()})
        return y

    freq = []
    for i in range(len(lo)):
        xs = np.tile(rng.uniform(lo, hi), (48, 1))
        xs[:, i] = rng.uniform(lo[i], hi[i], len(xs))
        freq.append(
            _frequency(
                xs[:, i], np.stack([probe(x, "axis") for x in xs]), max_frequency, 65
            )
        )
    xs = rng.uniform(lo, hi, (training, len(lo)))
    ys = np.stack([probe(x, "training") for x in xs])
    indices = list(product(range(3), repeat=len(lo)))
    basis = [_design(xs[:, i], w) for i, w in enumerate(freq)]
    design = np.column_stack(
        [np.prod([m[:, k] for m, k in zip(basis, idx)], axis=0) for idx in indices]
    )
    coef = np.linalg.lstsq(design, ys, rcond=None)[0]
    terms = []
    for y, w in zip(ys.T, coef.T):
        # Remove small terms only when the complete training predictions permit it.
        order = np.argsort(np.abs(w))
        chosen = np.arange(len(w))
        for i in order:
            trial = chosen[chosen != i]
            trial_w = np.linalg.lstsq(design[:, trial], y, rcond=None)[0]
            if np.max(np.abs(design[:, trial] @ trial_w - y)) <= atol:
                chosen = trial
        w = np.linalg.lstsq(design[:, chosen], y, rcond=None)[0]
        integers = np.rint(w)
        if np.max(np.abs(design[:, chosen] @ integers - y)) <= atol:
            w = integers
        if np.max(np.abs(design[:, chosen] @ w - y)) > atol:
            return None
        terms.append(tuple((float(c), indices[k]) for k, c in zip(chosen, w)))
    model = HarmonicProduct(tuple(freq), tuple(terms))
    for x in rng.uniform(lo, hi, (selection, len(lo))):
        if np.max(np.abs(model(x) - probe(x, "selection"))) > atol:
            return None
    return model
