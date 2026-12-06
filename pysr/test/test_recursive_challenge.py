import json

import numpy as np
import pytest

from pysr.recursive import challenge_callable


def challenge(function, predict, **overrides):
    config = {
        "reset": lambda: None,
        "bounds": [(-1, 1)],
        "seed": 19,
        "episodes": 4,
        "length": 6,
        "atol": 0.0,
    }
    return challenge_callable(function, predict=predict, **(config | overrides))


def test_stateful_witness_requires_prefix_and_reset():
    buffer = np.zeros(2)
    calls = []

    def reset():
        buffer[:] = 0
        calls.append(0)

    def step(x):
        buffer[:] = [x, buffer[0]]
        calls[-1] += 1
        return buffer

    def wrong(x):
        return np.column_stack((x, np.zeros(len(x))))

    report = challenge(step, wrong, reset=reset)
    w = report["witness"]
    assert report["failing_episodes"] == 4
    assert calls == [6] * 4
    assert len(w["inputs"]) == 2
    reset()
    for row in w["inputs"]:
        value = step(*row)
    assert w["observed"] == value[w["channel"]]
    assert w["predicted"] == wrong(np.array(w["inputs"]))[-1, w["channel"]]


def test_corners_and_mixed_tolerances():
    report = challenge(lambda x: float(abs(x) == 1), lambda x: np.zeros(len(x)))
    assert report["witness"]["mode"] == "corners"
    assert report["failing_episodes"] == 1
    report = challenge(lambda x: 10 + x, lambda x: 10 + x + 0.01, rtol=0.002)
    assert report["status"] == "sampled_agreement"
    assert report["witness"] is None


def test_invalid_prediction_is_json_safe():
    report = challenge(lambda x: 0.0, lambda x: np.full(len(x), np.nan))
    json.dumps(report, allow_nan=False)
    assert report["witness"]["predicted"] == "nan"
    with pytest.raises(ValueError, match="shapes differ"):
        challenge(lambda x: [x, x], lambda x: x)
