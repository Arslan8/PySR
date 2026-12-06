import json
from dataclasses import asdict

import numpy as np
import pytest

from pysr.recursive.rational import RationalMap, fit_rational


def test_homogeneous_denominator():
    rng = np.random.default_rng(34)

    def sample(n):
        x = rng.uniform(0.2, 2, (n, 3))
        return x, (x[:, 0] * x[:, 1] - 2) / (x[:, 2] + x[:, 1] ** 2)

    x, y = sample(128)
    model = fit_rational(x, y, validation_data=sample(64))
    restored = RationalMap(**json.loads(json.dumps(asdict(model))))
    x, y = sample(128)
    np.testing.assert_allclose(restored(x), y, atol=1e-10, rtol=0)


def test_bounds_and_zero_output():
    x = np.arange(8.0)[:, None]
    y = np.zeros(8)
    model = fit_rational(x, y, validation_data=(x, y), max_terms=2)
    np.testing.assert_array_equal(model(x), y)
    with pytest.raises(ValueError, match="bounds"):
        fit_rational(x, y, validation_data=(x, y), max_degree=-1)
