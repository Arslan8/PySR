"""Variable lengths, ordinary reductions, and an out-of-family regression control."""

import numpy as np
import pytest

from pysr.recursive import RecursiveVectorPySRRegressor
from pysr.recursive.expressions import Node
from pysr.recursive.tensor import evaluate_tensor
from pysr.recursive.vector_search import propose


def test_vector_proposals_obey_vocabulary_and_row_boundaries():
    rng = np.random.default_rng(9)
    rows = []
    for n in (3, 8, 3, 12, 5):
        a, b = rng.normal(size=(2, n))
        rows.append((a, b, np.array([np.sum(a - b)])))
    trees, count = propose(rows, {1: ["sum"], 2: ["-"]}, 2, 0, 7)
    assert count == 1
    for a, b, y in rows:
        np.testing.assert_allclose(
            evaluate_tensor(trees[0], (a, b), {}, 20, vector=True), y
        )


def test_broadcast_and_invalid_domain():
    x = Node("variable", 0)
    mean = Node("primitive", "mean", (x,))
    center = Node("primitive", "-", (x, mean))
    a = np.arange(5.0)
    np.testing.assert_equal(
        evaluate_tensor(center, (a,), {}, 10, vector=True), a - a.mean()
    )
    assert evaluate_tensor(center, (a,), {}, 10) is None
    root = Node("primitive", "sqrt", (center,))
    with np.errstate(invalid="ignore"):
        assert evaluate_tensor(root, (a,), {}, 10, vector=True) is None


def test_incompatible_pair():
    model = RecursiveVectorPySRRegressor()
    rows = [(np.ones(3), np.ones(4), [1.0])]
    with pytest.raises(ValueError, match="equal-length"):
        model.fit(rows, validation_data=rows)


def test_recursive_proposals_handle_offset_and_scale():
    rng = np.random.default_rng(11)
    rows = []
    for i in range(96):
        n = (5, 8, 12)[i % 3]
        rho = rng.uniform(-1, 1)
        a, noise = rng.normal(size=(2, n))
        b = rho * a + np.sqrt(1 - rho * rho) * noise
        a = a * rng.uniform(0.6, 2) + rng.uniform(-2, 2)
        b = b * rng.uniform(0.6, 2) + rng.uniform(-2, 2)
        rows.append((a, b, np.array([np.corrcoef(a, b)[0, 1]])))
    model = RecursiveVectorPySRRegressor()
    trees, _ = propose(rows, model.config["base_operators"], 8, 2, 48)
    for length in (4, 31):
        a, b = rng.normal(size=(2, length))
        got = evaluate_tensor(trees[0], (4 * a - 3, b + 2), {}, 100, vector=True)
        np.testing.assert_allclose(got, [np.corrcoef(a, b)[0, 1]], atol=1e-12)


def test_vector_fit_and_reload(tmp_path):
    rng = np.random.default_rng(91)
    rows = []
    for n in (4, 7, 3, 8, 2, 11, 15):
        a, b = rng.normal(size=(2, n))
        rows.append((a, b, [np.sum(a - b)]))
    model = RecursiveVectorPySRRegressor(
        base_operators={1: ["sum"], 2: ["-"]},
        transform_depth=0,
        maxsize=8,
        rounds=1,
        total_search_budget=1,
    )
    model.fit(rows[:4], validation_data=rows[4:6])
    model.save(tmp_path)
    restored = RecursiveVectorPySRRegressor.load(tmp_path)
    a, b, y = rows[-1]
    np.testing.assert_allclose(restored.predict(a, b), y)
    assert restored.discovery_history_[0]["proposal_evaluations"] == 1
