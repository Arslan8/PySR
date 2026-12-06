import json
from dataclasses import asdict

import pytest

from pysr.recursive.unsigned import UnsignedMap, fit_unsigned_callable


@pytest.mark.parametrize(
    "op,k,b",
    [
        ("affine", 223, 19),
        ("reciprocal", 247, 0),
        ("divide", 231, 0),
        ("divide", 255, 0),
        ("affine", 0, 17),
    ],
)
def test_exact_unsigned_recovery(op, k, b):
    target = UnsignedMap(8, op, k, b)
    model = fit_unsigned_callable(target, bits=8)
    restored = UnsignedMap(**json.loads(json.dumps(asdict(model))))
    assert all(restored(x) == target(x) for x in range(1, 256))
    assert restored.equation()
    with pytest.raises(ValueError, match="domain"):
        restored(0)


def test_reject_nonrepresentable_and_invalid_outputs():
    assert fit_unsigned_callable(lambda x: (x * x) & 255, bits=8) is None
    with pytest.raises(ValueError, match="outside"):
        fit_unsigned_callable(lambda x: 256, bits=8)
