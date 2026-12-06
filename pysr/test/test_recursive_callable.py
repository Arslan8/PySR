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


def test_feedback_selects_autonomous_recurrence(tmp_path):
    from pysr.recursive.history import FeedbackHistoryModel, InputHistoryModel

    state = []

    def step(x):
        y = 1.2 * x if not state else 0.6 * state[-1] - x
        state.append(y)
        return y

    out = tmp_path / "feedback"
    fit = recover_callable(
        step,
        [(-2, 2)],
        reset=state.clear,
        output=out,
        training=16,
        selection=8,
        episode_length=35,
        max_order=3,
        feedback=True,
    )
    assert isinstance(fit, FeedbackHistoryModel)
    data = json.loads((out / "history.json").read_text())
    restored = FeedbackHistoryModel(
        InputHistoryModel(tuple(tuple(r) for r in data["rules"])),
        tuple(data["recurrence"]),
    )
    x = np.random.default_rng(11).normal(size=300)
    state.clear()
    np.testing.assert_allclose(restored.predict(x), [step(v) for v in x], atol=1e-11)
    np.testing.assert_equal(restored.predict([]), [])


def test_opaque_callable_needs_no_source(tmp_path):
    import math

    class Estimator:
        def fit(self, x, y, *, validation_data):
            np.testing.assert_array_equal(y, [math.sin(v) for v in x[:, 0]])

        def save(self, path):
            pass

    recover_callable(
        math.sin,
        [(-1, 1)],
        output=tmp_path / "opaque",
        training=12,
        selection=4,
        estimator=Estimator(),
    )
    assert (
        json.loads((tmp_path / "opaque/manifest.json").read_text())["source_sha256"]
        is None
    )


@pytest.mark.parametrize("decay", [0.0, -0.4])
def test_multiple_input_histories(tmp_path, decay):
    from pysr.recursive.history import FeedbackHistoryModel, load_history

    state = []

    def step(a, b):
        y = a + 3 * b + (0 if not state else state[-1][0] + decay * state[-1][1])
        state.append((a - 2 * b, y))
        return y

    out = tmp_path / "multichannel"
    recover_callable(
        step,
        [(-1, 1)] * 2,
        reset=state.clear,
        output=out,
        training=24,
        selection=8,
        episode_length=20,
        max_order=3,
    )
    m = load_history(out / "history.json")
    assert isinstance(m, FeedbackHistoryModel) == bool(decay)
    x = np.random.default_rng(42).normal(size=(200, 2))
    state.clear()
    np.testing.assert_allclose(m.predict(x), [step(*row) for row in x], atol=1e-11)
    with pytest.raises(ValueError, match="width"):
        m.predict(x[:, 0])


def test_symbolic_transition_scores_rollout_and_resets(tmp_path, monkeypatch):
    from pysr.recursive import RecursiveHistoryPySRRegressor
    from pysr.recursive.expressions import Node

    # Candidate copies the previous output. Its autonomous predictions stay
    # zero even though observed previous outputs in the selection rows grow.
    previous = Node("variable", 1)
    estimator = RecursiveHistoryPySRRegressor(rounds=1, total_search_budget=1)
    monkeypatch.setattr(estimator, "_search", lambda *a, **k: [(previous, "front")])
    train = [(np.ones((3, 1)), np.array([1.0, 2.0, 3.0]))]
    valid = train + [(np.ones((2, 1)), np.array([1.0, 2.0]))]
    estimator.fit(train, validation_data=valid)
    y = np.array([1.0, 2.0, 3.0, 1.0, 2.0])
    assert estimator.equations_[0]["loss"] == pytest.approx(np.mean(y**2) / np.var(y))
    estimator.save(tmp_path)
    restored = RecursiveHistoryPySRRegressor.load(tmp_path)
    assert "previous y" in restored.format_model()
    np.testing.assert_array_equal(restored.predict([1.0, 2.0, 3.0]), [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="width"):
        restored.predict(np.ones((2, 2)))


@pytest.mark.parametrize("precision", [32, 64])
def test_nonlinear_transition_replay_and_precision(tmp_path, monkeypatch, precision):
    from pysr.recursive import RecursiveHistoryPySRRegressor
    from pysr.recursive.expressions import Node

    # Supply one fixture equation to verify replay and persistence, independent
    # of the stochastic discovery experiment.
    x, prev = Node("variable", 0), Node("variable", 1)
    tree = Node("primitive", "*", (x, Node("primitive", "+", (x, prev))))
    estimator = RecursiveHistoryPySRRegressor(
        precision=precision, rounds=1, total_search_budget=1
    )
    monkeypatch.setattr(estimator, "_search", lambda *a, **k: [(tree, "front")])
    state = []

    def step(a):
        value = a * (a + (state[-1] if state else 0))
        state.append(value)
        return value

    run = tmp_path / "run"
    recover_callable(
        step,
        [(-0.75, 0.75)],
        reset=state.clear,
        estimator=estimator,
        training=5,
        selection=3,
        episode_length=6,
        output=run,
    )
    frozen = RecursiveHistoryPySRRegressor.load(run)
    inputs = [0.25, -0.5, 0.75, 0.0]
    state.clear()
    expected = [step(v) for v in inputs]
    assert frozen.predict(inputs).dtype == np.dtype(f"float{precision}")
    np.testing.assert_array_equal(frozen.predict(inputs), expected)
    np.testing.assert_array_equal(frozen.predict(inputs[:2]), expected[:2])
