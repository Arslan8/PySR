"""Fit affine vector recurrences and select them by autonomous episode replay."""

import json
from pathlib import Path

import numpy as np

from .history import _inputs


def _episodes(data):
    result = []
    for x, y in data:
        x, y = _inputs(x), np.asarray(y, dtype=float)
        if (
            y.ndim != 2
            or len(y) != len(x)
            or not len(x)
            or not y.shape[1]
            or not np.isfinite(y).all()
        ):
            raise ValueError("expected aligned finite input and output matrices")
        if result and (x.shape[1], y.shape[1]) != (
            result[0][0].shape[1],
            result[0][1].shape[1],
        ):
            raise ValueError("episode channel width changed")
        result.append((x, y))
    if not result:
        raise ValueError("expected at least one episode")
    return result


def _lagged(values, lag):
    if lag == 0:
        return values
    shifted = np.zeros_like(values)
    shifted[lag:] = values[:-lag]
    return shifted


class VectorAffineHistoryRegressor:
    """Search bounded input/output lag orders and diagonal or full feedback matrices.

    Inputs and outputs before reset are zero. Each predict call starts a new
    episode. The selection objective is mean per-channel normalized squared
    rollout error plus a penalty per fitted scalar coefficient.
    """

    def __init__(
        self, *, max_input_lags=0, max_feedback_lags=2, coupled=True, penalty=1e-7
    ):
        if any(
            type(v) is not int or v < 0 for v in (max_input_lags, max_feedback_lags)
        ):
            raise ValueError("lag bounds must be nonnegative integers")
        if type(coupled) is not bool or not np.isfinite(penalty) or penalty < 0:
            raise ValueError("invalid coupling or complexity penalty")
        self.config = {
            "max_input_lags": max_input_lags,
            "max_feedback_lags": max_feedback_lags,
            "coupled": coupled,
            "penalty": penalty,
        }

    def fit(self, episodes, *, validation_data):
        train, valid = map(_episodes, (episodes, validation_data))
        nx, ny = train[0][0].shape[1], train[0][1].shape[1]
        if (nx, ny) != (valid[0][0].shape[1], valid[0][1].shape[1]):
            raise ValueError("training and selection channel counts differ")
        targets = np.vstack([y for _, y in train])
        var = np.var(np.vstack([y for _, y in valid]), axis=0)
        scale = np.where(var > 0, var, 1.0)
        best = None
        history = []
        for p in range(self.config["max_input_lags"] + 1):
            for q in range(self.config["max_feedback_lags"] + 1):
                design = np.vstack(
                    [
                        np.column_stack(
                            [
                                np.ones(len(x)),
                                *(_lagged(x, k) for k in range(p + 1)),
                                *(_lagged(y, k) for k in range(1, q + 1)),
                            ]
                        )
                        for x, y in train
                    ]
                )
                split = 1 + (p + 1) * nx
                for full in (
                    (False, True)
                    if q and ny > 1 and self.config["coupled"]
                    else (False,)
                ):
                    entry = {
                        "input_lags": p,
                        "feedback_lags": q,
                        "feedback": "full" if full else ("diagonal" if q else "none"),
                    }
                    history.append(entry)
                    coefficients = np.zeros((design.shape[1], ny))
                    count = 0
                    for j in range(ny):
                        cols = (
                            np.arange(design.shape[1])
                            if full
                            else np.r_[np.arange(split), split + j + ny * np.arange(q)]
                        )
                        coef, _, rank, _ = np.linalg.lstsq(
                            design[:, cols], targets[:, j], rcond=None
                        )
                        if rank != len(cols):
                            break
                        coefficients[cols, j] = coef
                        count += len(cols)
                    else:
                        params = (
                            coefficients[0].copy(),
                            coefficients[1:split].reshape(p + 1, nx, ny).copy(),
                            coefficients[split:].reshape(q, ny, ny).copy(),
                        )
                        with np.errstate(over="ignore", invalid="ignore"):
                            residuals = np.vstack(
                                [self._rollout(x, *params) - y for x, y in valid]
                            )
                            error = float(np.mean(residuals**2 / scale))
                        if not np.isfinite(error):
                            entry["status"] = "invalid_rollout"
                            continue
                        score = error + self.config["penalty"] * count
                        entry.update(
                            normalized_mse=error, score=score, coefficients=count
                        )
                        if best is None or score < best[0]:
                            best = score, params
                        continue
                    entry["status"] = "underidentified"
        if best is None:
            raise ValueError("no identifiable finite vector recurrence")
        self.intercept_, self.input_weights_, self.feedback_weights_ = best[1]
        self.history_ = history
        return self

    @staticmethod
    def _rollout(x, intercept, inputs, feedback):
        y = np.tile(intercept, (len(x), 1))
        for lag, matrix in enumerate(inputs):
            if lag < len(x):
                y[lag:] += x[: len(x) - lag] @ matrix
        for i in range(len(x)):
            for lag in range(min(i, len(feedback))):
                y[i] += y[i - lag - 1] @ feedback[lag]
        return y

    def predict(self, x):
        x = _inputs(x)
        if x.shape[1] != self.input_weights_.shape[1]:
            raise ValueError("input width differs from fitted model")
        return self._rollout(
            x, self.intercept_, self.input_weights_, self.feedback_weights_
        )

    def format_model(self):
        terms = ["c", "B0 @ x[t]"] + [
            f"B{k} @ x[t-{k}]" for k in range(1, len(self.input_weights_))
        ]
        terms += [f"A{k} @ y[t-{k}]" for k in range(1, len(self.feedback_weights_) + 1)]
        lines = ["y[t] = " + " + ".join(terms), f"c = {self.intercept_.tolist()}"]
        for prefix, start, weights in (
            ("B", 0, self.input_weights_),
            ("A", 1, self.feedback_weights_),
        ):
            lines.extend(
                f"{prefix}{k} = {matrix.T.tolist()}"
                for k, matrix in enumerate(weights, start)
            )
        return "\n".join(lines)

    def save(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        data = {
            "schema": 1,
            "config": self.config,
            "intercept": self.intercept_.tolist(),
            "input_weights": self.input_weights_.tolist(),
            "feedback_weights": self.feedback_weights_.tolist(),
            "search": self.history_,
        }
        (path / "vector_history.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )

    @classmethod
    def load(cls, directory):
        data = json.loads((Path(directory) / "vector_history.json").read_text())
        if data["schema"] != 1:
            raise ValueError("unsupported vector history schema")
        model = cls(**data["config"])
        c, b, a = (
            np.asarray(data[k], dtype=float)
            for k in ("intercept", "input_weights", "feedback_weights")
        )
        if (
            c.ndim != 1
            or not len(c)
            or b.ndim != 3
            or not b.shape[0]
            or not b.shape[1]
            or b.shape[2] != len(c)
        ):
            raise ValueError("invalid stored input coefficients")
        if a.shape == (0,):
            a = a.reshape(0, len(c), len(c))
        if (
            a.ndim != 3
            or a.shape[1:] != (len(c), len(c))
            or len(a) > model.config["max_feedback_lags"]
            or len(b) - 1 > model.config["max_input_lags"]
            or (
                not model.config["coupled"]
                and np.any(a[:, ~np.eye(len(c), dtype=bool)])
            )
            or not all(np.isfinite(m).all() for m in (c, b, a))
        ):
            raise ValueError("invalid stored recurrence")
        model.intercept_, model.input_weights_, model.feedback_weights_ = c, b, a
        model.history_ = data["search"]
        return model
