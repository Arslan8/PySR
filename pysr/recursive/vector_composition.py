"""Bounded composition of previously learned fixed-width bilinear operators."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import product

import numpy as np

from .bilinear import BilinearMap
from .expressions import Node


def _apply(node, inputs, library, children):
    if node.kind == "slice":
        slot, start, width = map(int, node.value.split(":"))
        return inputs[slot][:, start : start + width]
    a, b = children
    if node.kind == "primitive" and node.value == "*":
        return a * b
    if node.kind != "learned":
        raise ValueError("unknown expression node")
    op = library[node.value]
    return np.stack([op(x, y) for x, y in zip(a, b)])


@dataclass(frozen=True)
class VectorComposition:
    lengths: tuple
    terms: tuple
    library: tuple

    def __call__(self, a, b):
        inputs = tuple(np.asarray(x, dtype=float)[None, ...] for x in (a, b))
        if any(x.shape != (1, n) for x, n in zip(inputs, self.lengths)):
            raise ValueError("incompatible input lengths")
        library = dict(self.library)

        def visit(node):
            return _apply(node, inputs, library, tuple(map(visit, node.children)))

        return sum(c * visit(node)[0] for c, node in self.terms)

    def equation(self, arguments=("A", "B")):
        def render(node):
            if node.kind == "slice":
                slot, start, width = map(int, node.value.split(":"))
                name = arguments[slot]
                if width == self.lengths[slot]:
                    return name
                if width == 1:
                    return f"{name}[{start}]"
                return f"{name}[{start}:{start + width}]"
            left, right = map(render, node.children)
            if node.kind == "primitive":
                return f"({left} * {right})"
            return f"{node.value}({left}, {right})"

        return " + ".join(f"{c:g} * {render(node)}" for c, node in self.terms)

    def pack(self):
        return {
            "lengths": self.lengths,
            "terms": [[c, n.pack()] for c, n in self.terms],
            "library": {name: op.pack() for name, op in self.library},
        }

    @classmethod
    def unpack(cls, data):
        return cls(
            tuple(data["lengths"]),
            tuple((c, Node.unpack(n)) for c, n in data["terms"]),
            tuple(
                (name, BilinearMap.unpack(op)) for name, op in data["library"].items()
            ),
        )


def _features(inputs, output_width, library, budget, degree):
    widths = {1, output_width}
    for op in library.values():
        widths.update(op.shape)
    levels = [[] for _ in range(degree + 1)]
    seen = set()
    attempts = 0

    def add(d, node, values):
        # Collapse proportional signs on the probes. Validation checks the
        # selected representative as an executable expression on fresh inputs.
        nonzero = values.flat[np.argmax(values != 0)]
        if nonzero == 0:
            return
        canonical = values if nonzero > 0 else -values
        signature = (values.shape, sha256((canonical + 0.0).tobytes()).digest())
        if signature not in seen:
            seen.add(signature)
            levels[d].append((node, values))

    for slot, x in enumerate(inputs):
        for width in sorted(widths):
            for start in range(x.shape[1] - width + 1):
                node = Node("slice", f"{slot}:{start}:{width}")
                add(1, node, _apply(node, inputs, library, ()))
    for d in range(2, degree + 1):
        for k in range(1, d):
            for (left, a), (right, b) in product(levels[k], levels[d - k]):
                p, q = a.shape[1], b.shape[1]
                ops = [
                    ("learned", name)
                    for name, op in library.items()
                    if op.shape[1:] == (p, q)
                ]
                if p == 1 or q == 1:
                    ops.append(("primitive", "*"))
                for kind, name in ops:
                    if attempts >= budget:
                        return levels, attempts
                    attempts += 1
                    node = Node(kind, name, (left, right))
                    add(d, node, _apply(node, inputs, library, (a, b)))
    return levels, attempts


def fit_vector_composition(
    function,
    lengths,
    *,
    library,
    random_state=0,
    training_calls=96,
    validation_calls=24,
    max_candidates=20000,
    max_degree=3,
    max_terms=8,
    log=None,
    statistics=None,
):
    """Fit a sparse linear combination of slices, scaled vectors and library calls.

    Budget counts attempted typed products and calls. Query inputs are dense
    integers in [-3,3]. Exact validation is required for promotion.
    """
    lengths = tuple(lengths)
    if len(lengths) != 2 or any(
        type(n) is not int or n < 1
        for n in (
            *lengths,
            training_calls,
            validation_calls,
            max_candidates,
            max_degree,
            max_terms,
        )
    ):
        raise ValueError("expected positive dimensions and budgets")
    rng = np.random.default_rng(random_state)

    def probe(split, count):
        inputs = tuple(rng.integers(-3, 4, (count, n)).astype(float) for n in lengths)
        outputs = []
        for a, b in zip(*inputs):
            y = np.atleast_1d(
                np.asarray(function(a.copy(), b.copy()), dtype=float)
            ).copy()
            if y.ndim != 1 or not y.size or not np.isfinite(y).all():
                raise ValueError("expected finite vector output")
            if log is not None:
                log({"split": split, "a": a.tolist(), "b": b.tolist(), "y": y.tolist()})
            outputs.append(y)
        return inputs, np.stack(outputs)

    inputs, targets = probe("training", training_calls)
    levels, attempts = _features(
        inputs, targets.shape[1], library, max_candidates, max_degree
    )
    pool = [
        (node, col.ravel())
        for level in levels
        for node, col in level
        if col.shape == targets.shape
    ]
    if statistics is not None:
        statistics.update(attempts=attempts, output_candidates=len(pool))
    if not pool:
        return None
    columns = np.stack([col for _, col in pool], axis=1)
    norms = np.linalg.norm(columns, axis=0)
    target = targets.ravel()
    residual = target.copy()
    selected = []
    for _ in range(min(max_terms, len(pool))):
        scores = np.abs(columns.T @ residual) / norms
        scores[selected] = -1
        selected.append(int(np.argmax(scores)))
        matrix = columns[:, selected]
        coefficients = np.linalg.lstsq(matrix, target, rcond=None)[0]
        residual = target - matrix @ coefficients
        if np.max(np.abs(residual)) < 1e-8:
            rounded = np.round(coefficients, 12)
            terms = tuple(
                (float(c), pool[i][0]) for i, c in zip(selected, rounded) if c != 0
            )
            if not terms:
                return None
            names = {
                n.value for _, tree in terms for n in tree.walk() if n.kind == "learned"
            }
            model = VectorComposition(
                lengths, terms, tuple((k, library[k]) for k in sorted(names))
            )
            val, ys = probe("validation", validation_calls)
            if all(np.array_equal(model(a, b), y) for a, b, y in zip(*val, ys)):
                return model
            break
    return None
