import json
from dataclasses import asdict

import pytest

from pysr.recursive.byte_stream import ByteRecurrence, fit_byte_callable


def rotating_xor(data):
    state = 13
    for byte in data:
        state = (((state << 1) | (state >> 7)) & 255) ^ byte
    return state


@pytest.mark.parametrize(
    "function,family",
    [(rotating_xor, "xor"), (lambda data: sum(data) % 256, "modular")],
)
def test_buffer_callable(function, family):
    calls = []
    model, decisions = fit_byte_callable(function, bits=8, log=calls.append)
    assert model.family == family
    assert decisions[family] == "fits"
    assert len(calls) == 513
    restored = ByteRecurrence(**json.loads(json.dumps(asdict(model))))
    for data in (b"", b"\xff\0", bytes(range(256)) * 4):
        assert restored.predict(data) == function(data)
    for state, byte in ((-1, 0), (256, 0), (0, 256)):
        with pytest.raises(ValueError):
            restored.step(state, byte)


def test_inconsistent_oracle():
    model, decisions = fit_byte_callable(lambda d: sum(x * x for x in d) % 256, bits=8)
    assert model is None
    assert set(decisions) == {"modular", "xor"}


def test_invalid_output_width():
    with pytest.raises(ValueError, match="unsigned range"):
        fit_byte_callable(lambda _: 256, bits=8)
