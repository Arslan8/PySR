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
    assert all(status != "fits" for status in decisions.values())


def test_invalid_output_width():
    with pytest.raises(ValueError, match="unsigned range"):
        fit_byte_callable(lambda _: 256, bits=8)


def test_learns_coupled_byte_lanes():
    def coupled(data):
        lo, hi = 12, 62
        for byte in data:
            lo, hi = (1 + hi - byte) % 255, (lo + hi + byte) % 255
        return lo + (hi << 8)

    model, _ = fit_byte_callable(coupled, bits=16)
    assert model.family == "lanes_mod255"
    assert model.coefficients == (1, -1, 0, 1, 0, 1, 1, 1)
    restored = ByteRecurrence(**json.loads(json.dumps(asdict(model))))
    assert restored.predict(bytes(range(256))) == coupled(bytes(range(256)))


def test_zero_representations():
    def subtract(data):
        value = 255
        for byte in data:
            value -= byte
            if value < 0:
                value += 255
        return value

    model, _ = fit_byte_callable(subtract, bits=8)
    assert model.family == "lanes_bounded255"
    for data in (b"", bytes([255]), bytes([0, 255, 255]), bytes(range(256))):
        assert model.predict(data) == subtract(data)
