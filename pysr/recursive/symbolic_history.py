"""Discover a nonlinear scalar transition with one observable feedback coordinate."""

import numpy as np

from .driver import RecursivePySRRegressor, fingerprint
from .expressions import evaluate
from .history import _episodes, _inputs


class RecursiveHistoryPySRRegressor(RecursivePySRRegressor):
    """Fit reset-delimited episodes using current arguments and the last output.

    The last expression variable denotes the previous output, initialized to
    zero at reset. Candidate selection scores autonomous validation rollouts.
    """

    _model_kind = "symbolic_history"

    @staticmethod
    def _rows(episodes):
        return (
            np.vstack([np.column_stack((x, np.r_[0.0, y[:-1]])) for x, y in episodes]),
            np.concatenate([y for _, y in episodes]),
        )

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
        row = np.zeros((count, width + 1), dtype=values.dtype)
        for step in range(length):
            row[:, :-1] = inputs[:, step, :]
            row[:, -1] = evaluate(tree, row, self.operator_library_)
            values[:, step] = row[:, -1]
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
        return f"x{self.n_features_in_ - 1} = previous y (zero at reset)\n{rule}"

    def predict(self, inputs):
        inputs = _inputs(inputs)
        if inputs.shape[1] + 1 != self.n_features_in_:
            raise ValueError("input width differs from fitted model")
        return self._rollout(self.equations_[0]["tree"], inputs[None])[0]
