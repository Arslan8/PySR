"""Recursive SR for equal-length vector pairs and a scalar response."""

import time

import numpy as np

from .driver import fingerprint
from .expressions import TENSOR_PRIMITIVES
from .indexed import _buffer, _observations
from .tensor import RecursiveTensorPySRRegressor
from .vector_search import propose


class RecursiveVectorPySRRegressor(RecursiveTensorPySRRegressor):
    """Seed a serial TypeSpec search with compositions learned from training pairs."""

    _model_kind = "paired-vector"
    _vector = True
    _supported_primitives = TENSOR_PRIMITIVES

    def __init__(
        self,
        *,
        base_operators=None,
        beam_width=8,
        transform_depth=2,
        maxsize=48,
        **kwargs,
    ):
        if base_operators is None:
            base_operators = {1: ["mean", "sum", "sqrt"], 2: ["+", "-", "*", "/"]}
        super().__init__(base_operators=base_operators, maxsize=maxsize, **kwargs)
        self.primitives.remove("indexed")
        if not self.primitives.intersection(("mean", "sum")):
            raise ValueError("vector search requires a reduction")
        if (
            type(beam_width) is not int
            or beam_width < 1
            or type(transform_depth) is not int
            or transform_depth < 0
        ):
            raise ValueError("invalid proposal search bounds")
        self.config.update(beam_width=beam_width, transform_depth=transform_depth)

    def fit(self, training, *, validation_data):
        started = time.monotonic()
        train, selection = map(_observations, (training, validation_data))

        def pack(rows):
            X = np.empty((len(rows), 2), dtype=object)
            y = np.empty(len(rows), dtype=object)
            for i, (a, b, target) in enumerate(rows):
                if (
                    a.shape != b.shape
                    or a.size > self.config["max_elements"]
                    or target.shape != (1,)
                ):
                    raise ValueError(
                        "expected equal-length bounded vectors and singleton target"
                    )
                X[i, 0], X[i, 1], y[i] = a, b, target
            return X, y

        X, y = pack(train)
        V, target = pack(selection)
        self.n_features_in_ = 2
        self.split_ids_ = {
            name: fingerprint(*(x for row in rows for x in row))
            for name, rows in [("training", train), ("selection", selection)]
        }
        self._proposals, self._count = propose(
            train,
            self.config["base_operators"],
            self.config["beam_width"],
            self.config["transform_depth"],
            min(self.config["maxsize"], self.config["max_expanded_size"]),
        )
        return self._fit_rounds(X, y, V, target, started)

    def _seeds(self, active):
        if not self.equations_:
            return {t.key: self._seed_text(t) for t in self._proposals}
        return super()._seeds(active)

    def _search(self, X, y, **kwargs):
        yield from super()._search(X, y, **kwargs)
        if not self.equations_:
            kwargs["statistics"]["proposal_evaluations"] = self._count
            for t in self._proposals:
                yield t, "vector proposal"

    def predict(self, a, b):
        a, b = (_buffer(x, flat=True) for x in (a, b))
        if a.shape != b.shape or a.size > self.config["max_elements"]:
            raise ValueError("expected equal-length bounded vectors")
        return super().predict(a, b)

    def predict_flat(self, a, b, *, output_length):
        if output_length != 1:
            raise ValueError("vector search predicts singleton outputs")
        return self.predict(a, b)
