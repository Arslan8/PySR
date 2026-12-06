"""Identify a matrix congruence at a fixed operating point."""

import numpy as np


def fit_congruence(baseline, diagonal_responses, amplitude, *, atol=1e-9):
    """Recover F in M(P) = F P F.T + baseline for positive diagonal F.

    Supply M(0) and the outputs for P = amplitude * e_j e_j.T in order.
    The diagonal experiments determine each column up to sign. This family
    fixes that ambiguity by requiring F[j,j] > 0. Test on dense inputs to
    establish consistency with cross terms between distinct columns.
    """
    baseline = np.asarray(baseline, dtype=float)
    responses = np.asarray(diagonal_responses, dtype=float)
    if baseline.ndim != 2 or baseline.shape[0] != baseline.shape[1]:
        raise ValueError("expected a square baseline matrix")
    n = len(baseline)
    if (
        not n
        or responses.shape != (n, n, n)
        or not np.isfinite(amplitude)
        or amplitude <= 0
        or not np.isfinite(atol)
        or atol < 0
        or not np.isfinite(baseline).all()
        or not np.isfinite(responses).all()
    ):
        raise ValueError(
            "expected finite aligned diagonal interventions and positive amplitude"
        )
    f = np.empty_like(baseline)
    for j, measured in enumerate(responses):
        response = (measured - baseline) / amplitude
        pivot = response[j, j]
        if not np.isfinite(pivot) or pivot <= 0:
            raise ValueError("rank-one intervention has no positive pivot")
        col = response[:, j] / np.sqrt(pivot)
        if not np.allclose(np.outer(col, col), response, atol=atol, rtol=0):
            raise ValueError("inconsistent rank-one intervention")
        f[:, j] = col
    return f
