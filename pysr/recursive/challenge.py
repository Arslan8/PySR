"""Challenge frozen causal models against resettable real-valued callables."""

import numpy as np


def _compare(function, reset, predict, inputs):
    reset()
    outputs = []
    for row in inputs:
        value = np.atleast_1d(np.array(function(*row), dtype=float, copy=True))
        if value.ndim != 1 or not value.size or not np.isfinite(value).all():
            raise ValueError("target returned an invalid observation")
        outputs.append(value)
    truth = np.stack(outputs)
    prediction = np.asarray(predict(inputs.copy()), dtype=float)
    if prediction.ndim == 1:
        prediction = prediction[:, None]
    if prediction.shape != truth.shape:
        raise ValueError("predicted and observed episode shapes differ")
    return truth, prediction


def _episode(rng, bounds, length, mode):
    lo, hi = bounds.T
    if mode == "uniform":
        return rng.uniform(lo, hi, (length, len(lo)))
    if mode == "constant":
        return np.tile(rng.uniform(lo, hi), (length, 1))
    if mode == "switch":
        values = rng.uniform(lo, hi, (2, len(lo)))
        return values[(np.arange(length) >= length // 2).astype(int)]
    return np.where(rng.integers(2, size=(length, len(lo))), hi, lo)


def challenge_callable(
    function, *, reset, predict, bounds, seed, episodes, length, atol, rtol=0.0
):
    """Return sampled agreement or an observed counterexample on fresh episodes.

    predict accepts one complete input episode starting at reset and must be
    causal. Tolerances are elementwise relative to the target observation.
    Each group of four episodes covers uniform, constant, switch and corner
    inputs. Both callables must behave deterministically from reset.
    """
    bounds = np.asarray(bounds, dtype=float)
    if (
        bounds.ndim != 2
        or bounds.shape[1] != 2
        or not len(bounds)
        or not np.isfinite(bounds).all()
        or np.any(bounds[:, 0] >= bounds[:, 1])
    ):
        raise ValueError("expected finite increasing input bounds")
    if any(type(n) is not int or n < 1 for n in (episodes, length)):
        raise ValueError("episode count and length must be positive integers")
    if not np.all(np.isfinite([atol, rtol])) or min(atol, rtol) < 0:
        raise ValueError("expected finite nonnegative tolerances")
    rng = np.random.default_rng(seed)
    modes = ("uniform", "constant", "switch", "corners")
    witness = None
    failures = 0
    for i in range(episodes):
        mode = modes[i % len(modes)]
        inputs = _episode(rng, bounds, length, mode)
        truth, prediction = _compare(function, reset, predict, inputs)
        with np.errstate(over="ignore", invalid="ignore"):
            bad = ~np.isfinite(prediction) | ~np.isclose(
                prediction, truth, atol=atol, rtol=rtol
            )
        positions = np.argwhere(bad)
        if len(positions):
            failures += 1
            t, j = map(int, positions[0])
            if witness is None or t + 1 < len(witness["inputs"]):
                value = prediction[t, j]
                witness = {
                    "episode": i,
                    "mode": mode,
                    "inputs": inputs[: t + 1].tolist(),
                    "channel": j,
                    "observed": float(truth[t, j]),
                    "predicted": float(value) if np.isfinite(value) else str(value),
                }
    return {
        "status": "counterexample" if failures else "sampled_agreement",
        "seed": seed,
        "episodes": episodes,
        "length": length,
        "bounds": bounds.tolist(),
        "atol": atol,
        "rtol": rtol,
        "target_calls": episodes * length,
        "failing_episodes": failures,
        "witness": witness,
    }
