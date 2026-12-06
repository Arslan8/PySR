"""Frozen, public-output regression with observations from the unmodified Replay tool."""

import json
from pathlib import Path

import numpy as np
from native_replay import numeric_inputs
from replay_comparison import rollout


def test_predicted_outputs_against_full_native_ekf2():
    fixture = json.loads(
        (Path(__file__).parent / "checkpoints/063/native-fixture.json").read_text()
    )
    raw, pressure = numeric_inputs(fixture["seed"], fixture["frames"], True)
    values, ready, heading = rollout(
        raw, held_startup_clock=True, pressure=pressure, yaw_updates=True
    )
    assert ready == 49
    assert heading
    np.testing.assert_allclose(
        values[fixture["frames_checked"]], fixture["outputs"], atol=1e-7, rtol=0
    )
