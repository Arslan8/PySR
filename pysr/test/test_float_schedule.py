import json

import numpy as np
import pytest

from pysr.recursive.bilinear import BilinearMap
from pysr.recursive.float_schedule import FloatSchedule, matches_polynomial


def test_certificate_accepts_equivalent_order_and_rejects_wrong_sign():
    # a*b0 + a*b1 vs a*(b0+b1).
    model = BilinearMap((1, 1, 2), ((0, 0, 0, 1), (0, 0, 1, 1)))
    factored = FloatSchedule((1, 2), (("+", 1, 2), ("*", 0, 3)), (4,))
    assert matches_polynomial(factored, model)
    wrong = FloatSchedule((1, 2), (("-", 1, 2), ("*", 0, 3)), (4,))
    assert not matches_polynomial(wrong, model)
    restored = FloatSchedule.unpack(json.loads(json.dumps(factored.pack())))
    high = np.finfo(np.float32).max
    assert np.isposinf(restored([0.5], [high, high])[0])
    assert np.isfinite(model([0.5], [high, high])[0])


def test_invalid_dependency_and_shape():
    with pytest.raises(ValueError, match="dependency"):
        FloatSchedule((1, 1), (("*", 1, 2),), (2,))
    model = FloatSchedule((1, 1), (("*", 0, 1),), (2,))
    with pytest.raises(ValueError, match="inputs"):
        model([1, 2], [1])
