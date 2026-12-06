"""Real TypeSpec registration, numerical semantics and staged-registry compatibility."""

import numpy as np
import pytest

from pysr.recursive import (
    RecursivePySRRegressor,
    RecursiveTensorPySRRegressor,
    tensor_backend,
)
from pysr.recursive.expressions import Node, definition
from pysr.recursive.indexed import IndexedOperator, Layout


def test_compiled_indexed_operators():
    # Include a rank-one reduction with reversed, noncommutative arithmetic.
    ops = [
        IndexedOperator(Layout(((0, 1), (1,)), 1, True), "-", True, reduction)
        for reduction in ("min", "max", "product", "sum")
    ] + [IndexedOperator(Layout(((1, 0), (0, 1)), 2, False), "/", False, None)]
    defs = [
        definition(
            Node("indexed", op.encode(), (Node("argument", 0), Node("argument", 1))),
            2,
            {},
            {"indexed"},
            64,
        )
        for op in ops
    ]
    library = {d.name: d for d in defs}
    rt = tensor_backend.preflight({}, list(library), library, 32, 9)
    for op, fn in zip(ops, rt.operator_functions[2]):
        a = np.arange(1.0, 7.0).reshape(2, 3)
        b = np.arange(1.0, 4.0) if op.layout.reduce_axis else np.ones((3, 2))

        def apply(a, b, fn=fn):
            result = fn(rt.module._convert_value(a), rt.module._convert_value(b))
            return np.asarray(result.data)

        np.testing.assert_allclose(apply(a, b), op(a, b))
        assert apply(a, b[:1]).size == 0
        assert (
            apply(
                np.ones((8, 8)),
                np.ones(8) if op.layout.reduce_axis else np.ones((8, 8)),
            ).size
            == 0
        )


def test_real_tensor_search_roundtrip(tmp_path):
    def observations(dims, seed):
        rng = np.random.default_rng(seed)
        for m, k, n in dims:
            for _ in range(2):
                a, b = rng.normal(size=(m, k)), rng.normal(size=(k, n))
                yield a.ravel(), b.ravel(), (a @ b).ravel()

    model = RecursiveTensorPySRRegressor(
        base_operators={2: ["+", "*"]}, rounds=1, total_search_budget=2, maxsize=9
    )
    model.fit(
        observations([(2, 3, 5), (3, 2, 4)], 0),
        validation_data=observations([(4, 3, 2)], 1),
    )
    model.save(tmp_path)
    frozen = model.load(tmp_path)
    rng = np.random.default_rng(11)
    a, b = rng.normal(size=(5, 4)), rng.normal(size=(4, 2))
    np.testing.assert_allclose(frozen.predict(a, b), a @ b)
    np.testing.assert_array_equal(
        frozen.predict(a, b).ravel(),
        frozen.predict_flat(a.ravel(), b.ravel(), output_length=10),
    )
    info = frozen.discovery_history_[0]
    assert info["evaluations"] > 0
    assert {d["status"] for d in info["decisions"]} == {"provisional", "accepted"}
    assert info["decisions"][0]["training_candidates"] > 1
    with pytest.raises(ValueError, match="schema"):
        RecursivePySRRegressor.load(tmp_path)
    with pytest.raises(ValueError, match="shape"):
        frozen.predict(a, b.T)


def test_rejected_tensor_proposal_preserves_primitive_model(monkeypatch, tmp_path):
    from pysr.recursive.backend import RegistrationError

    def reject(*args):
        raise RegistrationError("fixture registration failure")

    def primitive_search(*args, active, **kwargs):
        assert not active
        yield (
            Node("primitive", "+", (Node("variable", 0), Node("variable", 1))),
            "front",
        )

    monkeypatch.setattr(tensor_backend, "preflight", reject)
    monkeypatch.setattr(tensor_backend, "search", primitive_search)

    def rows(seed):
        rng = np.random.default_rng(seed)
        for n in (5, 7):
            a, b = rng.normal(size=(2, n))
            yield a, b, a + b

    model = RecursiveTensorPySRRegressor(rounds=1, total_search_budget=1)
    model.fit(rows(0), validation_data=rows(1))
    assert model.discovery_history_[0]["decisions"][0]["status"] == "rejected"
    model.save(tmp_path)
    a, b, y = next(rows(2))
    np.testing.assert_equal(model.load(tmp_path).predict_flat(a, b, output_length=5), y)


def test_seed_expands_composite_and_preserves_nested_indexed_calls():
    op = IndexedOperator(Layout(((0, 2), (2, 1)), 2, True), "*", False, "sum")
    body = Node("indexed", op.encode(), (Node("argument", 0), Node("argument", 1)))
    d = definition(body, 2, {}, {"indexed"}, 64)
    model = RecursiveTensorPySRRegressor()
    model.operator_library_ = {d.name: d}
    a, b = Node("variable", 0), Node("variable", 1)
    nested = Node("indexed", op.encode(), (Node("indexed", op.encode(), (a, b)), a))
    assert model._compatible_seed(nested, [d.name]) == Node(
        "learned", d.name, (Node("learned", d.name, (a, b)), a)
    )
    assert model._compatible_seed(nested, []) is None
