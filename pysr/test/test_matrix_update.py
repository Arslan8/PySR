import json

import numpy as np
import pytest

from pysr.recursive.matrix_update import MatrixUpdate, fit_matrix_update


def test_region_and_access_patterns_learned_from_callable():
    def oracle(mats, k):
        a, b = mats
        out = a.copy()
        out[:, k] = 2 * b.T[:, k] - a[:, k]
        return out

    model = fit_matrix_update(oracle, 5, 2)
    assert model.conditions == ("col==k",)
    restored = MatrixUpdate.unpack(json.loads(json.dumps(model.pack())))
    a, b = np.random.default_rng(17).normal(size=(2, 7, 7))
    np.testing.assert_allclose(restored((a, b), 4), oracle((a, b), 4))
    with pytest.raises(ValueError, match="square"):
        restored((a, b[:2]), 1)


def test_nonlinear_target_rejected():
    assert fit_matrix_update(lambda m, k: m[0] ** 2, 4, 1) is None
