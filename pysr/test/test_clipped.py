import numpy as np

from pysr.recursive.clipped import fit_clipped_affine


def test_clipping_is_learned_from_calls():
    rng = np.random.default_rng(12)
    x = rng.uniform(-8, 8, (500, 2))
    v = rng.uniform(-8, 8, (100, 2))

    def oracle(a):
        return a[:, 0] + np.clip(0.7 * a[:, 1] + 0.2, -1.5, 2.0)

    model = fit_clipped_affine(x, oracle(x), validation_data=(v, oracle(v)))
    assert model.baseline == 0
    np.testing.assert_allclose(model(v), oracle(v), atol=1e-12)


def test_rank_deficient_observations():
    x = np.ones((12, 2))
    assert fit_clipped_affine(x, x[:, 0], validation_data=(x, x[:, 0])) is None
