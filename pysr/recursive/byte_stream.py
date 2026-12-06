"""Identify exact affine transitions from live integer-valued buffer functions."""

import operator
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class ByteRecurrence:
    bits: int
    initial: int
    family: str
    coefficients: tuple[int, ...]

    def __post_init__(self):
        if (
            type(self.bits) is not int
            or not 1 <= self.bits <= 64
            or self.family not in ("xor", "modular")
        ):
            raise ValueError("invalid recurrence type")
        count = self.bits + 9 if self.family == "xor" else 3
        object.__setattr__(
            self, "coefficients", tuple(map(operator.index, self.coefficients))
        )
        object.__setattr__(self, "initial", operator.index(self.initial))
        if len(self.coefficients) != count or any(
            not 0 <= v < 1 << self.bits for v in (self.initial, *self.coefficients)
        ):
            raise ValueError("invalid coefficients")

    def step(self, state, byte):
        state, byte = operator.index(state), operator.index(byte)
        if not 0 <= state < 1 << self.bits or not 0 <= byte < 256:
            raise ValueError("state or byte outside declared range")
        if self.family == "modular":
            offset, a, b = self.coefficients
            return (offset + a * state + b * byte) % (1 << self.bits)
        # Features in ascending bit order: intercept, old output, next byte.
        mask = 1 | (state << 1) | (byte << (self.bits + 1))
        output = 0
        while mask:
            bit = mask & -mask
            output ^= self.coefficients[bit.bit_length() - 1]
            mask ^= bit
        return output

    def predict(self, data: bytes):
        state = self.initial
        for byte in data:
            state = self.step(state, byte)
        return state


def _xor_coefficients(observations, bits):
    basis = {}
    for state, byte, result in observations:
        x = 1 | (state << 1) | (byte << (bits + 1))
        while x:
            pivot = x.bit_length() - 1
            if pivot not in basis:
                basis[pivot] = (x, result)
                break
            row, rhs = basis[pivot]
            x ^= row
            result ^= rhs
        if not x and result:
            return None
    coefficients = [0] * (bits + 9)
    for pivot, (row, result) in sorted(basis.items()):
        row ^= 1 << pivot
        while row:
            bit = row & -row
            result ^= coefficients[bit.bit_length() - 1]
            row ^= bit
        coefficients[pivot] = result
    return tuple(coefficients)


def _modular_coefficients(observations, bits):
    modulus = 1 << bits
    rows = [[1, state, byte, result] for state, byte, result in observations]
    for col in range(3):
        pivot = next((i for i in range(col, len(rows)) if rows[i][col] % 2), None)
        if pivot is None:
            return None
        rows[col], rows[pivot] = rows[pivot], rows[col]
        inverse = pow(rows[col][col], -1, modulus)
        rows[col] = [(v * inverse) % modulus for v in rows[col]]
        for i, row in enumerate(rows):
            if i != col:
                rows[i] = [(v - row[col] * w) % modulus for v, w in zip(row, rows[col])]
    return tuple(row[-1] for row in rows[:3])


def fit_byte_callable(function, *, bits, seed=0, episodes=32, length=16, log=None):
    """Probe complete prefixes; fit an observable-state transition with exact arithmetic.

    Return (model or None, candidate decisions). The optional log callback receives
    each live call. A rejected family leaves the oracle outputs unapproximated.
    """
    if (
        type(bits) != int
        or not 1 <= bits <= 64
        or any(type(v) is not int or v < 1 for v in (episodes, length))
    ):
        raise ValueError("invalid byte query bounds")
    rng = random.Random(seed)

    def query(data):
        value = operator.index(function(data))
        if not 0 <= value < 1 << bits:
            raise ValueError("output outside declared unsigned range")
        if log:
            log({"input": data.hex(), "output": value})
        return value

    initial = query(b"")
    observations = []
    for _ in range(episodes):
        prefix = b""
        state = initial
        for _ in range(length):
            byte = rng.randrange(256)
            prefix += bytes([byte])
            result = query(prefix)
            observations.append((state, byte, result))
            state = result
    decisions = {}
    for family, solver in (
        ("modular", _modular_coefficients),
        ("xor", _xor_coefficients),
    ):
        coef = solver(observations, bits)
        if coef is not None:
            model = ByteRecurrence(bits, initial, family, coef)
            if all(model.step(s, b) == y for s, b, y in observations):
                decisions[family] = "fits"
                return model, decisions
        decisions[family] = "inconsistent or underidentified"
    return None, decisions
