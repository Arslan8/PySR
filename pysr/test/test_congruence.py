import numpy as np
import pytest

from pysr.recursive.congruence import fit_congruence


def test_diagonal_probes_predict_dense_cross_terms():
    f = np.array([[0.8, -0.3, 0.7], [0.2, 0.9, -0.4], [0.1, 0.6, 1.1]])
    b = np.diag([0.2, 0.3, 0.5])
    probes = np.array([b + 0.25 * np.outer(v, v) for v in f.T])
    learned = fit_congruence(b, probes, 0.25)
    p = np.array([[1, 0.3, 0.1], [0.3, 2, -0.6], [0.1, -0.6, 1]])
    np.testing.assert_allclose(learned @ p @ learned.T + b, f @ p @ f.T + b)
    probes[1, 0, 0] += 0.01
    with pytest.raises(ValueError, match="inconsistent rank-one"):
        fit_congruence(b, probes, 0.25)
