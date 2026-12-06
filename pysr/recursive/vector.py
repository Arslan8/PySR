"""Recursive SR for equal-length vector pairs and a scalar response."""

import time

import numpy as np

from .driver import fingerprint
from .expressions import TENSOR_PRIMITIVES, Node, abstract, definition, size
from .indexed import _buffer, _observations
from .tensor import RecursiveTensorPySRRegressor
from .vector_search import propose, scalar_wrappers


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
        discover_components=False,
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
        self.config.update(
            beam_width=beam_width,
            transform_depth=transform_depth,
            discover_components=discover_components,
        )

    def fit(self, training, *, validation_data, reuse_operator=None):
        """Optionally register a closed binary definition learned on an earlier vector task."""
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
        components = (
            self.config["discover_components"]
            and self.config["max_learned_operators"] > 0
        )
        self._proposals, self._count = propose(
            train,
            self.config["base_operators"],
            self.config["beam_width"],
            self.config["transform_depth"],
            min(self.config["maxsize"], self.config["max_expanded_size"]),
            component_search=components,
        )
        initial = []
        rejected = []
        if components and self._proposals:
            candidate = self._proposals[0]
            body, binding = abstract(candidate)
            # Shared-transform proposals always visit the first operand first.
            if binding != (0, 1):
                raise ValueError("unexpected vector proposal argument order")
            d = definition(body, 2, {}, self.primitives, 64)
            initial.append(
                (
                    d,
                    {
                        "source": "vector component search",
                        "candidate": candidate.key,
                        "body": body.pack(),
                        "training_examples": len(train),
                    },
                )
            )
        if reuse_operator is not None:
            evidence = {
                "source": "transferred vector definition",
                "body": reuse_operator.body.pack(),
            }
            try:
                if reuse_operator.arity != 2 or reuse_operator.dependencies:
                    raise ValueError(
                        "transfer requires a closed binary primitive definition"
                    )
                d = definition(reuse_operator.body, 2, {}, self.primitives, 64)
                if d != reuse_operator:
                    raise ValueError("incompatible transferred definition")
            except ValueError as exc:
                rejected.append(
                    dict(
                        name=reuse_operator.name,
                        status="rejected",
                        reason=str(exc),
                        **evidence,
                    )
                )
            else:
                if initial and initial[0][0] == d:
                    initial[0][1]["also_transferred"] = True
                else:
                    initial.append((d, evidence))
        return self._fit_rounds(
            X, y, V, target, started, initial=initial, rejected=rejected
        )

    def _seeds(self, active):
        if not self.equations_:
            trees = list(self._proposals)
            for name in active:
                args = tuple(Node("variable", i) for i in (0, 1))
                component = Node("learned", name, args)
                # Also let a transferred call consume newly transformed inputs.
                if self.provenance_[component.value][
                    "source"
                ] == "transferred vector definition" or self.provenance_[
                    component.value
                ].get("also_transferred"):
                    unary = self.config["base_operators"].get(1, [])
                    for op in unary:
                        transformed = tuple(
                            Node("primitive", op, (arg,)) for arg in args
                        )
                        tree = Node("learned", component.value, transformed)
                        if (
                            size(tree, self.operator_library_)
                            <= self.config["max_expanded_size"]
                        ):
                            trees.append(tree)
                for op, arity in scalar_wrappers(self.config["base_operators"]):
                    tree = Node("primitive", op, (component,) * arity)
                    if (
                        size(tree, self.operator_library_)
                        <= self.config["max_expanded_size"]
                    ):
                        trees.append(tree)
            return {t.key: self._seed_text(t) for t in trees}
        return super()._seeds(active)

    def _search(self, X, y, **kwargs):
        yield from super()._search(X, y, **kwargs)
        if not self.equations_:
            kwargs["statistics"]["proposal_evaluations"] = self._count
            for t in self._proposals:
                yield t, "vector proposal"

    def _display_name(self, definition):
        from .naming import vector_operator_name

        return vector_operator_name(definition.body)

    def predict(self, a, b):
        a, b = (_buffer(x, flat=True) for x in (a, b))
        if a.shape != b.shape or a.size > self.config["max_elements"]:
            raise ValueError("expected equal-length bounded vectors")
        return super().predict(a, b)

    def predict_flat(self, a, b, *, output_length):
        if output_length != 1:
            raise ValueError("vector search predicts singleton outputs")
        return self.predict(a, b)
