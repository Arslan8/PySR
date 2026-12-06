import json

import numpy as np

from pysr.recursive.harmonic import HarmonicModel, fit_harmonic_callable


def test_recovers_shared_frequency_and_distinct_phases():
    def function(x):
        t = (x - 83) / 60
        return [3 + 2 * np.cos(6.7 * t), -5 * np.sin(6.7 * t), 7]

    log = []
    model = fit_harmonic_callable(function, (23, 143), atol=1e-6, log=log.append)
    assert [r["split"] for r in log].count("training") == 96
    assert model is not None
    assert abs(model.frequency - 6.7) < 1e-6
    assert (
        model.weights[0][2]
        == model.weights[1][1]
        == model.weights[2][1]
        == model.weights[2][2]
        == 0
    )
    restored = HarmonicModel.unpack(json.loads(json.dumps(model.pack())))
    np.testing.assert_allclose(
        restored(np.arange(23, 144)),
        np.stack([function(x) for x in range(23, 144)]),
        atol=1e-6,
    )


def test_rejects_mixed_frequencies():
    assert (
        fit_harmonic_callable(
            lambda x: [np.cos(x / 17), np.sin(x / 9)], (-100, 100), atol=1e-6
        )
        is None
    )
