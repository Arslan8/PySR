"""Numerical data only enters the fitter, including for the non-matmul controls."""

import numpy as np
import pytest

from pysr.recursive.indexed import fit_indexed_operator


def examples(fn, shapes, seed):
    rng = np.random.default_rng(seed)
    for m, k, n in shapes:
        a = rng.normal(size=(m, k))
        b = rng.normal(size=(k, n))
        yield a.ravel(), b.ravel(), fn(a, b).ravel()


@pytest.mark.parametrize("kind", ["matmul", "max_difference"])
def test_unseen_rectangles(kind):
    def reference(a, b):
        if kind == "matmul":
            return a @ b
        return (a[:, :, None] - b[None, :, :]).max(axis=1)

    op = fit_indexed_operator(
        examples(reference, [(2, 3, 5), (3, 2, 4)], 0),
        validation_data=examples(reference, [(4, 3, 2)], 1),
    )
    rng = np.random.default_rng(378)
    a, b = rng.normal(size=(3, 4)), rng.normal(size=(4, 2))
    np.testing.assert_allclose(op(a, b), reference(a, b))
    np.testing.assert_allclose(
        op.predict_flat(a.ravel(), b.ravel(), output_length=6), reference(a, b).ravel()
    )
    with pytest.raises(ValueError, match="incompatible"):
        op(a, b.T)
    with pytest.raises(ValueError, match="max_elements"):
        op(a, b, max_elements=2)
    if kind == "matmul":
        c = rng.normal(size=(2, 5))
        np.testing.assert_allclose(op(op(a, b), c), a @ b @ c)


def test_vector_pointwise():
    def rows(seed):
        rng = np.random.default_rng(seed)
        for n in (5, 7, 11):
            a, b = rng.normal(size=(2, n))
            yield a, b, a - b

    op = fit_indexed_operator(rows(0), validation_data=rows(1))
    assert str(op) == "Y[i] = A[i] - B[i]"
    a = np.arange(19.0)
    np.testing.assert_equal(op(a, a[::-1]), a - a[::-1])


@pytest.mark.parametrize("noise", [0, 0.03])
def test_soft_guide_preserves_fallback(noise):
    from pysr.recursive.guide import IndexedSearchGuide

    def target(a, b):
        return a @ b + noise

    train = list(examples(target, [(2, 3, 5), (3, 2, 4)], 8))
    validation = list(examples(target, [(4, 2, 3)], 12))
    expected = fit_indexed_operator(train, validation_data=validation)
    # Incorrect supervised label and prior both point to a different family.
    guide = IndexedSearchGuide({("-", "max"): 100}).fit([(("-", "max"), train)])
    stats = {}
    actual = fit_indexed_operator(
        train,
        validation_data=validation,
        guide=guide,
        exact_tolerance=1e-24,
        statistics=stats,
    )
    assert actual == expected
    assert stats["verified_early"] == (noise == 0)
    if noise:
        assert stats["training_candidates"] == stats["compatible_candidates"]


def test_callable_projection_composes_and_checks_validation():
    from pysr.recursive.indexed import fit_indexed_callable, fit_indexed_projection

    rows = []
    rule = fit_indexed_callable(lambda a, b: a - b, (4, 4), log=rows.append)
    assert len(rows) == 18

    def examples(split):
        for row in rows:
            if row["split"] == split:
                yield row["a"], row["b"], np.array(row["y"])[[2, 0]]

    train, selection = list(examples("training")), list(examples("selection"))
    model = fit_indexed_projection(
        train, validation_data=selection, library=[(rule, 4)]
    )
    assert model.indices == (2, 0)
    assert (
        fit_indexed_projection(
            train,
            validation_data=[(a, b, y + 1) for a, b, y in selection],
            library=[(rule, 4)],
        )
        is None
    )
