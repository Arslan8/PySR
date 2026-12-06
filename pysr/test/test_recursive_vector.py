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


def test_component_selection_with_only_outer_observations():
    from pysr.recursive.expressions import render

    rng = np.random.default_rng(145)
    rows = []
    for length in (4, 5, 7, 8, 11):
        a, b = rng.normal(size=(2, length))
        rows.append((a, b, [np.sum(a * b) ** 2]))
    programs, _ = propose(
        rows, {1: ["sum"], 2: ["+", "*"]}, 1, 0, 48, component_search=True
    )
    assert render(programs[0]) == "sum((x0 * x1))"


def test_rank_with_ties_and_transferred_binary_operator(tmp_path):
    from pysr.recursive.expressions import definition

    a0, a1 = (Node("argument", i) for i in (0, 1))
    body = Node("primitive", "sum", (Node("primitive", "*", (a0, a1)),))
    d = definition(body, 2, {}, {"sum", "*"}, 64)
    model = RecursiveVectorPySRRegressor(
        base_operators={1: ["sum", "rank"], 2: ["*"]},
        rounds=1,
        total_search_budget=1,
        maxsize=12,
        transform_depth=0,
        complexity_penalty=0.0,
    )
    rng = np.random.default_rng(14)
    from scipy.stats import rankdata

    rows = []
    for n in range(4, 15):
        a, b = rng.integers(0, 4, (2, n)).astype(float)
        rows.append((a, b, [rankdata(a) @ rankdata(b)]))
    model.fit(rows[:6], validation_data=rows[6:9], reuse_operator=d)
    model.save(tmp_path)
    restored = RecursiveVectorPySRRegressor.load(tmp_path)
    assert restored.operator_library_[d.name] == d
    assert restored._display_name(d) is None
    assert (
        restored.discovery_history_[0]["decisions"][0]["source"]
        == "transferred vector definition"
    )
    assert any(
        t.kind == "learned" and t.value == d.name
        for t in restored.equations_[0]["tree"].walk()
    )
    for a, b, y in rows[9:]:
        np.testing.assert_allclose(restored.predict(a, b), y)


@pytest.mark.parametrize("hint_primitive", ["+", "-"])
def test_transferred_hint_preserves_component_discovery(hint_primitive):
    from pysr.recursive.expressions import definition

    args = tuple(Node("argument", i) for i in (0, 1))
    body = Node("primitive", "sum", (Node("primitive", hint_primitive, args),))
    hint = definition(body, 2, {}, {"sum", hint_primitive}, 64)
    rng = np.random.default_rng(75)
    rows = []
    for n in range(3, 15):
        a, b = rng.normal(size=(2, n))
        rows.append((a, b, [np.sum(a * b) ** 2]))
    model = RecursiveVectorPySRRegressor(
        base_operators={1: ["sum"], 2: ["+", "*"]},
        discover_components=True,
        transform_depth=0,
        maxsize=16,
        rounds=1,
        total_search_budget=1,
        max_learned_operators=1,
        complexity_penalty=0.0,
    )
    model.fit(rows[:7], validation_data=rows[7:10], reuse_operator=hint)
    decisions = model.discovery_history_[0]["decisions"]
    assert any(
        d.get("source") == "vector component search" and d["status"] == "provisional"
        for d in decisions
    )
    assert any(d["name"] == hint.name and d["status"] == "rejected" for d in decisions)
    for a, b, y in rows[10:]:
        np.testing.assert_allclose(model.predict(a, b), y)
