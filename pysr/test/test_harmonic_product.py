import json

import numpy as np
import pytest

from pysr.recursive.harmonic_product import HarmonicProduct, fit_harmonic_product


def test_sparse_products_and_serialization():
    def target(row):
        x, y = row
        return [3 * np.sin(0.83 * x) * np.cos(2.21 * y) - 2 * np.cos(0.83 * x), 0]

    model = fit_harmonic_product(target, [(-3, 3)] * 2, atol=2e-6)
    assert model is not None
    np.testing.assert_allclose(model.frequencies, [0.83, 2.21], atol=1e-6)
    assert list(map(len, model.terms)) == [2, 0]
    restored = HarmonicProduct.unpack(json.loads(json.dumps(model.pack())))
    xs = np.random.default_rng(93).uniform(-3, 3, (120, 2))
    np.testing.assert_allclose(
        restored(xs), np.stack([target(x) for x in xs]), atol=2e-6
    )
    assert restored.equations(("x", "y"))[1] == "0"
    with pytest.raises(ValueError, match="dimension"):
        restored([1])


def test_rejects_missing_harmonics():
    model = fit_harmonic_product(
        lambda row: [np.sin(row[0]) + np.sin(3 * row[0])], [(-3, 3)], atol=1e-5
    )
    assert model is None
