import json

import numpy as np
import pytest

from pysr.recursive import VectorAffineHistoryRegressor
from pysr.recursive.callable import recover_callable


@pytest.mark.parametrize("delay", [0, 1])
def test_vector_history(delay, tmp_path):
    rng = np.random.default_rng(5)

    def episode(n):
        x = rng.normal(size=(n, 2))
        y = x.copy()
        if delay:
            y[1:] += 2 * x[:-1]
            for i in range(1, n):
                y[i] += 0.2 * y[i - 1, ::-1]
        return x, y

    model = VectorAffineHistoryRegressor(max_input_lags=2)
    model.fit([episode(3), episode(40)], validation_data=[episode(12)])
    assert len(model.input_weights_) == delay + 1
    assert len(model.feedback_weights_) == delay
    model.save(tmp_path)
    x, y = episode(60)
    np.testing.assert_allclose(model.load(tmp_path).predict(x), y, atol=1e-12)
    path = tmp_path / "vector_history.json"
    data = json.loads(path.read_text())
    data["feedback_weights"] = [[[1]]]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="invalid stored"):
        model.load(tmp_path)


def test_underidentified():
    episode = (np.ones((6, 2)), np.ones((6, 3)))
    with pytest.raises(ValueError, match="identifiable"):
        VectorAffineHistoryRegressor().fit([episode], validation_data=[episode])


@pytest.mark.parametrize("second,error", [([1], "width"), ([1, np.inf], "nonfinite")])
def test_invalid_observation(tmp_path, second, error):
    answers = iter([[0, 0], second])
    with pytest.raises(ValueError, match=error):
        recover_callable(
            lambda x: next(answers),
            [(-1, 1)],
            reset=lambda: None,
            output=tmp_path / "run",
            estimator=VectorAffineHistoryRegressor(),
            training=1,
            selection=1,
            episode_length=2,
        )


@pytest.mark.parametrize("pair", [(0, 0), (0, 1), (1, 1)])
def test_product_trials(pair, tmp_path):
    rng = np.random.default_rng(12)

    def episode(length):
        x = rng.normal(size=(length, 2))
        y = x.copy()
        lagged_product = x[:-1, pair[0]] * x[:-1, pair[1]]
        y[1:, 0] += lagged_product
        return x, y

    model = VectorAffineHistoryRegressor(
        max_input_lags=1, max_feedback_lags=0, max_product_trials=3
    )
    model.fit([episode(80)], validation_data=[episode(47)])
    assert model.product_ == pair
    model.save(tmp_path)
    x, y = episode(93)
    np.testing.assert_allclose(model.load(tmp_path).predict(x), y, atol=1e-12)
    assert "z[t-1]" in model.format_model()
    path = tmp_path / "vector_history.json"
    data = json.loads(path.read_text())
    data["product"] = [0, 2]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="input product"):
        model.load(tmp_path)


def test_product_budget_and_legacy_reload(tmp_path):
    x = np.random.default_rng(111).normal(size=(50, 2))
    episodes = [(x, x)]
    model = VectorAffineHistoryRegressor(max_product_trials=1, max_feedback_lags=0)
    model.fit(episodes, validation_data=[(-x, -x)])
    assert model.product_ is None
    assert [r.get("product") for r in model.history_] == [None, [0, 0]]
    model.save(tmp_path)
    path = tmp_path / "vector_history.json"
    data = json.loads(path.read_text())
    data["schema"] = 1
    del data["product"], data["config"]["max_product_trials"]
    path.write_text(json.dumps(data))
    assert np.array_equal(model.load(tmp_path).predict(x), model.predict(x))


def test_delayed_harmonic_round_trip(tmp_path):
    rng = np.random.default_rng(33)

    def episode(length):
        x = rng.uniform(-1, 1, (length, 2))
        y = x.copy()
        y[1:, 0] += np.cos(4.317 * x[:-1, 1] + 0.9)
        for t in range(1, length):
            y[t] += 0.2 * y[t - 1, ::-1]
        return x, y

    model = VectorAffineHistoryRegressor(
        max_input_lags=1, max_feedback_lags=1, max_harmonic_trials=2
    )
    model.fit([episode(40), episode(94)], validation_data=[episode(25)])
    assert model.harmonic_ == pytest.approx((1, 4.317), abs=1e-10)
    model.save(tmp_path)
    x, y = episode(63)
    np.testing.assert_allclose(model.load(tmp_path).predict(x), y, atol=1e-10)
    assert "cos(" in model.format_model()
    path = tmp_path / "vector_history.json"
    data = json.loads(path.read_text())
    data["schema"] = 3
    data["harmonic"] = data.pop("harmonics")[0]
    path.write_text(json.dumps(data))
    np.testing.assert_array_equal(model.load(tmp_path).predict(x), model.predict(x))
    data["harmonic"] = [2, 1.0]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="stored harmonic"):
        model.load(tmp_path)


def test_flat_frequency_objective():
    x = np.arange(12.0)[:, None]
    episode = (x, np.zeros_like(x))
    model = VectorAffineHistoryRegressor(max_harmonic_trials=1)
    model.fit([episode], validation_data=[episode])
    assert model.harmonic_ is None
    assert np.all(model.predict(x) == 0)


def test_joint_frequency_fit_and_budget(tmp_path):
    rng = np.random.default_rng(208)

    def episode(length):
        x = rng.uniform(-1, 1, (length, 3))
        y = x[:, :1].copy()
        y[:, 0] += np.sin(3.2 * x[:, 0]) + 0.7 * np.cos(7.23 * x[:, 1])
        return x, y

    model = VectorAffineHistoryRegressor(
        max_harmonic_trials=3, max_harmonic_pair_trials=1, max_feedback_lags=0
    )
    model.fit([episode(203)], validation_data=[episode(64)])
    paired = [r for r in model.history_ if "harmonics" in r]
    assert len(paired) == 1
    np.testing.assert_allclose(
        model.harmonics_, [(0, 3.2), (1, 7.23)], atol=1e-10, rtol=0.0
    )
    model.save(tmp_path)
    x, y = episode(100)
    np.testing.assert_allclose(model.load(tmp_path).predict(x), y, atol=1e-10, rtol=0.0)
    path = tmp_path / "vector_history.json"
    data = json.loads(path.read_text())
    data["harmonics"][1][0] = 0
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="stored harmonic"):
        model.load(tmp_path)


def test_lagged_periodic_interaction(tmp_path):
    rng = np.random.default_rng(311)

    def episode(length):
        x = rng.uniform(-1, 1, (length, 2))
        y = x.copy()
        a, b = np.sin(4.19 * x[:-1, 0] + 0.51), np.cos(7.67 * x[:-1, 1] - 0.27)
        y[1:, 0] += a * b + 0.15 * b
        y[1:, 1] -= a * b
        return x, y

    model = VectorAffineHistoryRegressor(
        max_input_lags=1,
        max_feedback_lags=0,
        max_harmonic_trials=2,
        max_interaction_trials=1,
    )
    model.fit([episode(101), episode(83)], validation_data=[episode(56)])
    assert model.interaction_
    np.testing.assert_allclose(
        model.harmonics_, [(0, 4.19), (1, 7.67)], atol=1e-10, rtol=0.0
    )
    winner = min((r for r in model.history_ if "score" in r), key=lambda r: r["score"])
    assert winner["score"] == pytest.approx(
        winner["normalized_mse"] + 1e-7 * (winner["coefficients"] + 12)
    )
    model.save(tmp_path)
    x, y = episode(81)
    np.testing.assert_allclose(model.load(tmp_path).predict(x), y, atol=1e-10, rtol=0.0)
    path = tmp_path / "vector_history.json"
    data = json.loads(path.read_text())
    data["harmonics"].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="stored harmonic"):
        model.load(tmp_path)


def test_composed_periodic_operand(tmp_path):
    rng = np.random.default_rng(779)

    def episode(n):
        x = rng.uniform(-1, 1, (n, 3))
        q = x[:, 0] * x[:, 2]
        y = x[:, :2].copy()
        y[1:, 1] += np.cos(6.72 * q[:-1] + 0.39) + 0.4 * q[:-1]
        return x, y

    model = VectorAffineHistoryRegressor(
        max_feedback_lags=0, max_input_lags=1, max_product_phase_trials=3
    )
    model.fit([episode(155)], validation_data=[episode(77)])
    assert model.product_ == (0, 2)
    assert model.harmonic_ == pytest.approx((3, 6.72), abs=1e-10)
    assert {tuple(r["product"]) for r in model.history_ if "harmonic" in r} == {
        (0, 0),
        (0, 1),
        (0, 2),
    }
    assert "q[t] = x[t][0] * x[t][2]" in model.format_model()
    model.save(tmp_path)
    x, y = episode(95)
    np.testing.assert_allclose(model.load(tmp_path).predict(x), y, atol=1e-10, rtol=0.0)
    path = tmp_path / "vector_history.json"
    data = json.loads(path.read_text())
    data["harmonics"][0][0] = 0
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="stored harmonic"):
        model.load(tmp_path)


def test_phase_expression_search_and_reload(tmp_path):
    rng = np.random.default_rng(772)

    def episode(n):
        x = rng.uniform(-1, 1, (n, 2))
        phase = 4.12 * (x[:, 0] ** 2 + x[:, 1] ** 2)
        y = x.copy()
        y[:, 1] += np.cos(phase + 0.23)
        return x, y

    model = VectorAffineHistoryRegressor(max_phase_expressions=256, max_feedback_lags=0)
    model.fit([episode(164)], validation_data=[episode(50)])
    assert model.phase_operand_ is not None
    assert 1 <= sum("operand" in row for row in model.history_) <= 4
    model.save(tmp_path)
    x, y = episode(95)
    np.testing.assert_allclose(model.load(tmp_path).predict(x), y, atol=1e-10, rtol=0.0)
    path = tmp_path / "vector_history.json"
    data = json.loads(path.read_text())
    data["operand"] = ["primitive", "+", [["variable", 0, []], ["variable", 2, []]]]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="unbound leaf"):
        model.load(tmp_path)
