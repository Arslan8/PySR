"""Discover a bounded causal linear input-history model from reset-delimited episodes."""

from dataclasses import dataclass

import numpy as np


def _episodes(episodes):
    result = []
    for x, y in episodes:
        x, y = (np.asarray(v, dtype=float) for v in (x, y))
        if (
            x.ndim != 1
            or not x.size
            or x.shape != y.shape
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError(
                "expected two finite scalar sequences of equal positive length"
            )
        result.append((x, y))
    if not result:
        raise ValueError("expected at least one episode")
    return result


@dataclass(frozen=True)
class InputHistoryModel:
    """One affine rule per available history length up to the selected order.

    Each tuple starts with an intercept, followed by newest-to-oldest input
    coefficients. Start a new prediction episode at each observed reset.
    """

    rules: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if not self.rules or any(
            len(row) != i + 2 or not np.isfinite(row).all()
            for i, row in enumerate(self.rules)
        ):
            raise ValueError("invalid causal input-history rules")

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("expected a finite scalar sequence")
        y = np.empty(x.size)
        for i in range(x.size):
            width = min(i + 1, len(self.rules))
            intercept, *weights = self.rules[width - 1]
            y[i] = intercept + np.dot(weights, x[i + 1 - width : i + 1][::-1])
        return y


def fit_input_history(training, *, validation_data, max_order=12, penalty=1e-7):
    """Fit using complete independent episodes, select order on validation MSE and cost."""
    if (
        type(max_order) != int
        or max_order < 1
        or not np.isfinite(penalty)
        or penalty < 0
    ):
        raise ValueError("invalid order bound or penalty")
    train, valid = map(_episodes, (training, validation_data))
    scale = np.var(np.concatenate([y for _, y in valid])) or 1.0
    best = None
    trace = []
    for order in range(1, max_order + 1):
        rules = []
        for width in range(1, order + 1):
            designs = []
            targets = []
            for x, y in train:
                if len(x) < width:
                    continue
                windows = np.lib.stride_tricks.sliding_window_view(x, width)[:, ::-1]
                count = len(windows) if width == order else 1
                designs.append(windows[:count])
                targets.append(y[width - 1 : width - 1 + count])
            if not designs:
                break
            A = np.vstack(designs)
            A = np.column_stack((np.ones(len(A)), A))
            coefficients, _, rank, _ = np.linalg.lstsq(
                A, np.concatenate(targets), rcond=None
            )
            if rank != width + 1:
                break
            rules.append(tuple(coefficients.tolist()))
        if len(rules) != order:
            trace.append({"order": order, "status": "underidentified"})
            continue
        model = InputHistoryModel(tuple(rules))
        mse = float(
            np.mean(np.concatenate([(model.predict(x) - y) ** 2 for x, y in valid]))
        )
        score = float(mse / scale + penalty * sum(map(len, rules)))
        trace.append({"order": order, "mse": mse, "score": score})
        if best is None or score < best[0]:
            best = score, model
    if best is None:
        raise ValueError("no identifiable input-history model")
    return best[1], trace
