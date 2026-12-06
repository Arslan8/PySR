"""Automatic indexed induction and recursive PySR search with real tensor leaves."""

import time
from math import prod

import numpy as np

from . import tensor_backend
from .driver import RecursivePySRRegressor, fingerprint
from .expressions import TENSOR_PRIMITIVES, Node, definition, dependencies
from .indexed import IndexedOperator, _buffer, _observations, fit_indexed_operator


def shaped_rows(rows, layout):
    X = np.empty((len(rows), 2), dtype=object)
    y = np.empty(len(rows), dtype=object)
    for i, (a, b, target) in enumerate(rows):
        sizes = layout.infer((a.size, b.size), target.size)
        if sizes is None:
            raise ValueError("ambiguous or incompatible tensor dimensions")
        for j, buf in enumerate((a, b)):
            X[i, j] = buf.reshape(tuple(sizes[k] for k in layout.operands[j]))
        y[i] = target.reshape(sizes[: layout.output_rank])
    return X, y


def evaluate_tensor(tree, inputs, library, limit, args=(), vector=False):
    if tree.kind == "variable":
        return inputs[tree.value]
    if tree.kind == "argument":
        return args[tree.value]
    children = tuple(
        evaluate_tensor(c, inputs, library, limit, args, vector) for c in tree.children
    )
    if any(c is None for c in children):
        return None
    if tree.kind == "learned":
        return evaluate_tensor(
            library[tree.value].body, inputs, library, limit, children, vector
        )
    if tree.kind == "indexed":
        op = IndexedOperator.decode(tree.value)
        sizes = op.layout.bind([c.shape for c in children])
        if sizes is None or prod(sizes) > limit:
            return None
        result = op._evaluate(children, sizes, limit)
    else:
        if (
            len(children) == 2
            and children[0].shape != children[1].shape
            and not (vector and any(c.shape == (1,) for c in children))
        ):
            return None
        result = TENSOR_PRIMITIVES[tree.value][1](*children)
    return result if np.isfinite(result).all() else None


class RecursiveTensorPySRRegressor(RecursivePySRRegressor):
    """Fit flat binary tensor observations, register the inferred rule and search its compositions."""

    _model_kind = "indexed-tensor"
    _vector = False

    def __init__(self, *, max_elements=1_000_000, shortlist=16, **kwargs):
        super().__init__(**kwargs)
        if self.config["precision"] != 64 or self.config["max_operator_arity"] < 2:
            raise ValueError("tensor search requires Float64 and arity at least two")
        if (
            type(max_elements) is not int
            or not 1 <= max_elements <= 2**63 - 1
            or type(shortlist) is not int
            or shortlist < 1
        ):
            raise ValueError("invalid indexed search bounds")
        self.config.update(max_elements=max_elements, shortlist=shortlist)
        self.primitives.add("indexed")

    def fit(self, training, *, validation_data, guide=None, exact_tolerance=None):
        started = time.monotonic()
        train, validation = map(_observations, (training, validation_data))
        statistics = {}
        op = fit_indexed_operator(
            train,
            validation_data=validation,
            shortlist=self.config["shortlist"],
            max_elements=self.config["max_elements"],
            statistics=statistics,
            guide=guide,
            exact_tolerance=exact_tolerance,
        )
        body = Node("indexed", op.encode(), (Node("argument", 0), Node("argument", 1)))
        d = definition(body, 2, {}, self.primitives, 64)
        X, y = shaped_rows(train, op.layout)
        V, target = shaped_rows(validation, op.layout)
        self.n_features_in_ = 2
        self.split_ids_ = {
            label: fingerprint(*(a for row in rows for a in row))
            for label, rows in (("training", train), ("selection", validation))
        }
        evidence = {
            "source": "indexed search",
            "training_examples": len(train),
            "validation_examples": len(validation),
            "body": body.pack(),
        }
        evidence.update(induction_seconds=time.monotonic() - started, **statistics)
        return self._fit_rounds(X, y, V, target, started, initial=[(d, evidence)])

    def _compatible_seed(self, tree, active):
        # Ordinary composite bodies expand into expressions. Indexed loops still
        # need their registered Julia function to appear in a PySR guess.
        mapping = {
            d.body.value: d.name
            for k in active
            if (d := self.operator_library_[k]).body.kind == "indexed"
        }

        def visit(node):
            children = tuple(visit(c) for c in node.children)
            if None in children:
                return None
            if node.kind == "indexed":
                name = mapping.get(node.value)
                return Node("learned", name, children) if name is not None else None
            return Node(node.kind, node.value, children)

        return visit(tree)

    def _seed_text(self, tree):
        return tensor_backend.expression_source(tree)

    def _search(self, X, y, **kwargs):
        return tensor_backend.search(X, y, limit=self.config["max_elements"], **kwargs)

    def _register(self, d):
        library = {**self.operator_library_, d.name: d}
        needed = dependencies([d.body], library) | {d.name}
        tensor_backend.preflight(
            self.config["base_operators"],
            [k for k in library if k in needed],
            library,
            self.config["max_elements"],
            self.config["maxsize"],
        )

    def _loss_scale(self, target):
        return float(np.mean([np.mean(t * t) for t in target])) or 1.0

    def _candidate_loss(self, tree, X, y, V, target, scale):
        with np.errstate(all="ignore"):
            loss = []
            for inputs, expected in zip(V, target):
                p = evaluate_tensor(
                    tree,
                    inputs,
                    self.operator_library_,
                    self.config["max_elements"],
                    vector=self._vector,
                )
                if p is None or p.shape != expected.shape:
                    return np.inf
                loss.append(np.mean((p - expected) ** 2))
            for inputs, expected in zip(X, y):
                p = evaluate_tensor(
                    tree,
                    inputs,
                    self.operator_library_,
                    self.config["max_elements"],
                    vector=self._vector,
                )
                if p is None or p.shape != expected.shape:
                    return np.inf
        return float(np.mean(loss) / scale)

    def _rewrite_matches(self, source, packed, V, trial):
        limit = self.config["max_elements"]
        with np.errstate(all="ignore"):
            return all(
                np.array_equal(
                    evaluate_tensor(source, row, trial, limit, vector=self._vector),
                    evaluate_tensor(packed, row, trial, limit, vector=self._vector),
                )
                for row in V
            )

    def predict(self, a, b):
        inputs = tuple(_buffer(x, flat=False) for x in (a, b))
        with np.errstate(all="ignore"):
            result = evaluate_tensor(
                self.equations_[0]["tree"],
                inputs,
                self.operator_library_,
                self.config["max_elements"],
                vector=self._vector,
            )
        if result is None:
            raise ValueError(
                "invalid tensor model evaluation: incompatible shape, bound, or numerical domain"
            )
        return result

    def predict_flat(self, a, b, *, output_length):
        op = next(
            IndexedOperator.decode(d.body.value)
            for d in self.operator_library_.values()
            if d.body.kind == "indexed"
        )
        inputs = tuple(_buffer(x, flat=True) for x in (a, b))
        sizes = op.layout.infer([x.size for x in inputs], output_length)
        if sizes is None:
            raise ValueError("ambiguous or incompatible tensor dimensions")
        result = self.predict(
            *(
                x.reshape(tuple(sizes[k] for k in axes))
                for x, axes in zip(inputs, op.layout.operands)
            )
        )
        if result.shape != sizes[: op.layout.output_rank]:
            raise ValueError("selected program returned an incompatible output shape")
        return result.ravel()
