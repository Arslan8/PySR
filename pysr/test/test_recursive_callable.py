"""Query-driven recovery, explicit state resets and durable failure logs."""

import json

import numpy as np
import pytest

from pysr.recursive.callable import recover_callable


def test_live_state_and_reset(tmp_path):
    state = []
    resets = []

    def reset():
        resets.append(True)
        state.clear()

    def target(x):
        y = -x + (0.7 * state[-1] if state else 0.0)
        state.append(x)
        return y

    out = tmp_path / "run"
    m = recover_callable(
        target,
        [(-2, 2)],
        output=out,
        reset=reset,
        training=8,
        selection=4,
        episode_length=12,
        max_order=4,
    )
    assert len(m.rules) == 2 and len(resets) == 12
    np.testing.assert_allclose(m.predict([1.0, 4.0, -3.0]), [-1.0, -3.3, 5.8])
    rows = [
        json.loads(line) for line in (out / "queries.jsonl").read_text().splitlines()
    ]
    assert sum("return" in r for r in rows) == 144
    assert sum(r.get("event") == "reset" for r in rows) == 12


def test_target_error_checkpoint(tmp_path):
    def target(x):
        raise RuntimeError("probe failed")

    out = tmp_path / "run"
    with pytest.raises(RuntimeError, match="probe failed"):
        recover_callable(target, [(0, 1)], output=out)
    row = json.loads((out / "queries.jsonl").read_text())
    assert "probe failed" in row["error"] and row["phase"] == "training"
