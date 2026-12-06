"""Discover a nonlinear scalar transition with bounded observable history."""

import numpy as np

from .driver import RecursivePySRRegressor, fingerprint
from .expressions import evaluate
from .history import _episodes, _inputs


class RecursiveHistoryPySRRegressor(RecursivePySRRegressor):
    """Fit reset-delimited episodes using current arguments and optional lagged inputs and outputs.

    History before reset is zero. Lag bounds make coordinates available
    without requiring their use. Candidate selection scores autonomous validation rollouts.
    """

    _model_kind = "symbolic_history"

    def __init__(self, *, input_lags=0, feedback_lags=1, **kwargs):
        super().__init__(**kwargs)
        if any(type(n) is not int or n < 0 for n in (input_lags, feedback_lags)):
            raise ValueError("lag counts must be nonnegative integers")
        self.config.update(input_lags=input_lags, feedback_lags=feedback_lags)

    def _rows(self, episodes):
        blocks = []
        p, q = self.config["input_lags"], self.config["feedback_lags"]
        for x, y in episodes:
            n, width = x.shape
            rows = np.zeros((n, (p + 1) * width + q))
            rows[:, :width] = x
            for lag in range(1, min(p + 1, n)):
                rows[lag:, lag * width : (lag + 1) * width] = x[:-lag]
            for lag in range(1, min(q + 1, n)):
                rows[lag:, (p + 1) * width + lag - 1] = y[:-lag]
            blocks.append(rows)
        return np.vstack(blocks), np.concatenate([y for _, y in episodes])

    def fit(self, episodes, *, validation_data):
        train, valid = map(_episodes, (episodes, validation_data))
        # Group equal lengths to evaluate independent episodes in parallel.
        groups = {}
        for x, y in valid:
            groups.setdefault(len(x), []).append((x, y))
        self._validation = []
        for group in groups.values():
            xs, ys = zip(*group)
            self._validation.append((np.stack(xs), np.stack(ys)))
        try:
            super().fit(*self._rows(train), validation_data=self._rows(valid))
            for name, data in (("training", train), ("selection", valid)):
                self.split_ids_[name + "_episode_lengths"] = fingerprint(
                    np.asarray([len(y) for _, y in data], dtype="int64")
                )
            return self
        finally:
            del self._validation

    def _rollout(self, tree, inputs):
        count, length, width = inputs.shape
        values = np.empty((count, length), dtype=f"float{self.config['precision']}")
        p, q = self.config["input_lags"], self.config["feedback_lags"]
        offset = (p + 1) * width
        row = np.zeros((count, offset + q), dtype=values.dtype)
        for step in range(length):
            for lag in range(min(step, p) + 1):
                row[:, lag * width : (lag + 1) * width] = inputs[:, step - lag, :]
            for lag in range(1, min(step, q) + 1):
                row[:, offset + lag - 1] = values[:, step - lag]
            values[:, step] = evaluate(tree, row, self.operator_library_)
        return values

    def _candidate_loss(self, tree, X, y, V, target, scale):
        if not np.isfinite(evaluate(tree, X, self.operator_library_)).all():
            return np.inf
        with np.errstate(all="ignore"):
            error = sum(
                np.sum((self._rollout(tree, xs).astype(float) - ys) ** 2)
                for xs, ys in self._validation
            )
        return float(error / len(target) / scale)

    def format_model(self, *, name_operator=None):
        rule = super().format_model(name_operator=name_operator)
        p, q = self.config["input_lags"], self.config["feedback_lags"]
        width = (self.n_features_in_ - q) // (p + 1)
        used = {
            n.value for n in self.equations_[0]["tree"].walk() if n.kind == "variable"
        }
        labels = [
            f"x{lag * width + i} = input {i} at t-{lag} (zero before reset)"
            for lag in range(1, p + 1)
            for i in range(width)
            if lag * width + i in used
        ]
        for lag in range(1, q + 1):
            if width * (p + 1) + lag - 1 not in used:
                continue
            name = "previous y" if lag == 1 else f"y at t-{lag}"
            labels.append(f"x{width * (p + 1) + lag - 1} = {name} (zero before reset)")
        return "\n".join([*labels, rule])

    def predict(self, inputs):
        inputs = _inputs(inputs)
        if (
            inputs.shape[1] * (self.config["input_lags"] + 1)
            + self.config["feedback_lags"]
            != self.n_features_in_
        ):
            raise ValueError("input width differs from fitted model")
        return self._rollout(self.equations_[0]["tree"], inputs[None])[0]
