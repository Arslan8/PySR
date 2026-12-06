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


def test_float32_refinement_preserves_grouping_and_signed_zero():
    from pysr.recursive.matrix_update import Float32MatrixUpdate, refine_float32_update

    def oracle(m, k):
        a, b = m
        with np.errstate(over="ignore"):
            y = np.float32(0.25) * (a + b)
        return np.where(np.arange(a.shape[0])[:, None] == k, b, y).astype(np.float32)

    base = MatrixUpdate(("row==k",), (0, 0, 1, 0), (0.25, 0, 0.25, 0))
    model = refine_float32_update(oracle, base, 4)
    assert model.outside_policy == "factor" and model.exclude is None
    restored = Float32MatrixUpdate.unpack(json.loads(json.dumps(model.pack())))
    a = np.full((4, 4), np.finfo(np.float32).max, np.float32)
    a[0, 0] = -0.0
    assert np.array_equal(
        restored((a, a), 2).view(np.uint32), oracle((a, a), 2).view(np.uint32)
    )
