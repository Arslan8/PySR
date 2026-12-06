import json

import numpy as np
import pytest

from pysr.recursive.bilinear import BilinearMap, fit_bilinear_callable


def test_reuse_measured_rule_on_shifted_inputs():
    def inner(a, b):
        return 3 * a[0] * b[1] - a[1] * b[0]

    op = fit_bilinear_callable(inner, (2, 2))

    def outer(a, b):
        return [a[0] * b[0], a[2] * b[2] - inner(a[1:], b[:2])]

    model = fit_bilinear_callable(outer, (3, 3), library=[op])
    assert model.calls == ((1, 1, 0, -1, op),)
    restored = BilinearMap.unpack(json.loads(json.dumps(model.pack())))
    a = np.array([0.5, 3, 4])
    b = np.array([1, -5, 7.5])
    np.testing.assert_equal(restored(a, b), outer(a, b))
    with pytest.raises(ValueError, match="buffer lengths"):
        restored(a, b[:-1])


def test_dense_mixtures_reject_basis_impersonator():
    log = []

    def nonlinear(a, b):
        return a @ b + a[0] * a[1]

    assert fit_bilinear_callable(nonlinear, (3, 3), log=log.append) is None
    assert sum(r["split"] == "basis" for r in log) == 9
    assert log[-1]["split"] == "validation"
