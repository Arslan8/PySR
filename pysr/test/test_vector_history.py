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
