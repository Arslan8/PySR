import json

import numpy as np
import pytest

from pysr.recursive.bilinear import fit_bilinear_callable
from pysr.recursive.vector_composition import VectorComposition, fit_vector_composition


def test_nested_learned_operator_and_serialization():
    def operation(a, b):
        return np.array(
            [a[0] * b[1] + 2 * a[1] * b[0], a[0] * b[0] - a[1] * b[1] + 3 * a[0] * b[1]]
        )

    op = fit_bilinear_callable(operation, (2, 2))

    def oracle(a, b):
        return b - 3 * operation(a, operation(a, b))

    stats = {}
    model = fit_vector_composition(
        oracle, (2, 2), library={"mix": op}, statistics=stats
    )
    assert model is not None and model.equation().count("mix(") >= 2
    model = VectorComposition.unpack(json.loads(json.dumps(model.pack())))
    a, b = np.array([4.0, -1.25]), np.array([1.5, 2.0])
    np.testing.assert_equal(model(a, b), oracle(a, b))
    assert 0 < stats["attempts"] <= 20000
    with pytest.raises(ValueError, match="lengths"):
        model(a, b.reshape(2, 1))


def test_budget_and_rejection():
    stats = {}
    model = fit_vector_composition(
        lambda a, b: np.sin(a + b),
        (2, 2),
        library={},
        max_candidates=1,
        statistics=stats,
    )
    assert model is None and stats["attempts"] == 1
