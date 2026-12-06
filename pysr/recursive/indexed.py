"""Bounded induction of binary indexed operators from row-major flat buffers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from math import isqrt, prod

import numpy as np

from .expressions import PRIMITIVES

REDUCERS = {"sum": np.sum, "product": np.prod, "max": np.max, "min": np.min}


def _shapes(length, rank):
    if rank == 1:
        yield (length,)
        return
    for d in range(1, isqrt(length) + 1):
        if length % d == 0:
            yield d, length // d
            if d * d != length:
                yield length // d, d


@dataclass(frozen=True)
class Layout:
    operands: tuple[tuple[int, ...], tuple[int, ...]]
    output_rank: int
    reduce_axis: bool

    def infer(self, lengths, output_length):
        """Return extents only when the three length constraints identify them."""
        result = None
        for shapes in product(
            *(_shapes(n, len(axes)) for n, axes in zip(lengths, self.operands))
        ):
            sizes = self.bind(shapes)
            if sizes is None or prod(sizes[: self.output_rank]) != output_length:
                continue
            if result is not None:
                return None
            result = sizes
        return result

    def bind(self, shapes):
        sizes = [None] * (self.output_rank + self.reduce_axis)
        for axes, shape in zip(self.operands, shapes):
            if len(axes) != len(shape):
                return None
            for axis, length in zip(axes, shape):
                if sizes[axis] is not None and sizes[axis] != length:
                    return None
                sizes[axis] = length
        return tuple(sizes)


def _layouts():
    for rank, reduced in product((1, 2), (False, True)):
        axes = range(rank + reduced)
        accesses = [access for n in (1, 2) for access in permutations(axes, n)]
        for a, b in product(accesses, repeat=2):
            if set(a + b) == set(axes):
                yield Layout((a, b), rank, reduced)


def _buffer(values, *, flat):
    values = np.asarray(values, dtype=np.float64)
    if (flat and values.ndim != 1) or not values.size or not np.isfinite(values).all():
        raise ValueError("expected nonempty finite numeric buffers")
    return values


@dataclass(frozen=True)
class IndexedOperator:
    layout: Layout
    primitive: str
    reverse: bool
    reducer: str | None

    def _evaluate(self, buffers, sizes, limit):
        if prod(sizes) > limit:
            raise ValueError("indexed iteration space exceeds max_elements")
        indices = np.ix_(*(np.arange(n) for n in sizes))
        values = []
        for buffer, axes in zip(buffers, self.layout.operands):
            array = buffer.reshape(tuple(sizes[i] for i in axes))
            values.append(array[tuple(indices[i] for i in axes)])
        if self.reverse:
            values.reverse()
        with np.errstate(all="ignore"):
            result = PRIMITIVES[self.primitive][1](*values)
            if self.reducer is not None:
                result = np.where(np.isfinite(result), result, np.nan)
                result = REDUCERS[self.reducer](result, axis=-1)
        return result

    def __call__(self, a, b, *, max_elements=1_000_000):
        """Apply the frozen operator using the supplied operands' actual dimensions."""
        buffers = tuple(_buffer(x, flat=False) for x in (a, b))
        sizes = self.layout.bind([x.shape for x in buffers])
        if sizes is None:
            raise ValueError("incompatible operand ranks or index extents")
        return self._evaluate(buffers, sizes, max_elements)

    def predict_flat(self, a, b, *, output_length, max_elements=1_000_000):
        """Infer extents from buffer lengths, requiring a unique solution."""
        buffers = tuple(_buffer(x, flat=True) for x in (a, b))
        sizes = self.layout.infer([x.size for x in buffers], output_length)
        if sizes is None:
            raise ValueError(
                "buffer lengths do not uniquely identify compatible extents"
            )
        return self._evaluate(buffers, sizes, max_elements).ravel()

    def encode(self):
        return json.dumps(
            [
                self.layout.operands,
                self.layout.output_rank,
                self.primitive,
                self.reverse,
                self.reducer,
            ],
            separators=(",", ":"),
        )

    @staticmethod
    @lru_cache(maxsize=128)
    def decode(value):
        operands, rank, primitive, reverse, reducer = json.loads(value)
        layout = Layout(tuple(tuple(a) for a in operands), rank, reducer is not None)
        if (
            type(rank) is not int
            or layout not in _layouts()
            or any(type(i) is not int for axes in operands for i in axes)
            or primitive not in ("+", "-", "*", "/")
            or type(reverse) is not bool
            or reducer not in (None, *REDUCERS)
        ):
            raise ValueError("invalid indexed operator encoding")
        return IndexedOperator(layout, primitive, reverse, reducer)

    def equation(self, operands=("A", "B")):
        axes = "ijk"

        def access(name, slots):
            return name + "[" + ",".join(axes[i] for i in slots) + "]"

        args = [
            access(name, slots) for name, slots in zip(operands, self.layout.operands)
        ]
        if self.reverse:
            args.reverse()
        body = f"{args[0]} {self.primitive} {args[1]}"
        if self.reducer:
            body = f"{self.reducer}_{axes[self.layout.output_rank]}({body})"
        return f"{access('Y', range(self.layout.output_rank))} = {body}"

    def __str__(self):
        return self.equation()


def _observations(rows):
    result = [tuple(_buffer(v, flat=True) for v in row) for row in rows]
    if not result or any(len(row) != 3 for row in result):
        raise ValueError("expected examples of (flat A, flat B, flat Y)")
    return result


def _extents(layout, rows, limit):
    extents = []
    for a, b, y in rows:
        sizes = layout.infer((a.size, b.size), y.size)
        if sizes is None or prod(sizes) > limit:
            return None
        extents.append(sizes)
    return extents


def _loss(op, rows, extents, limit):
    losses = []
    with np.errstate(all="ignore"):
        for (a, b, y), sizes in zip(rows, extents):
            prediction = op._evaluate((a, b), sizes, limit).ravel()
            mse = np.mean((prediction - y) ** 2)
            losses.append(mse / (np.mean(y**2) or 1.0))
    value = float(np.mean(losses))
    return value if np.isfinite(value) else float("inf")


def fit_indexed_operator(
    training,
    *,
    validation_data,
    shortlist=16,
    max_elements=1_000_000,
    statistics=None,
    guide=None,
    exact_tolerance=None,
):
    """Fit one dynamic index program. Each example is three flat numeric buffers."""
    if shortlist < 1 or max_elements < 1:
        raise ValueError("search bounds must be positive")
    train, selection = map(_observations, (training, validation_data))
    if exact_tolerance is not None and (
        not np.isfinite(exact_tolerance) or exact_tolerance < 0
    ):
        raise ValueError("exact_tolerance must be finite and nonnegative")
    pool = []
    candidates = []
    scored = 0
    selected = 0
    for layout in _layouts():
        extents = _extents(layout, train, max_elements)
        if extents is None:
            continue
        for primitive in ("+", "-", "*", "/"):
            for reverse in (False, True) if primitive in ("-", "/") else (False,):
                for reducer in REDUCERS if layout.reduce_axis else (None,):
                    op = IndexedOperator(layout, primitive, reverse, reducer)
                    candidates.append((op, extents))
    if guide is not None:
        weights, default = guide.priorities(train)
        candidates.sort(
            key=lambda item: weights.get((item[0].primitive, item[0].reducer), default),
            reverse=True,
        )
    checked = {}
    best = None
    for op, extents in candidates:
        scored += 1
        loss = _loss(op, train, extents, max_elements)
        if not np.isfinite(loss):
            continue
        cost = sum(map(len, op.layout.operands)) + op.layout.reduce_axis
        pool.append((loss, cost, str(op), op))
        if exact_tolerance is not None and loss <= exact_tolerance:
            validation_extents = _extents(op.layout, selection, max_elements)
            if validation_extents is not None:
                selected += 1
                score = _loss(op, selection, validation_extents, max_elements)
                checked[op] = score
                if score <= exact_tolerance:
                    best = (score, loss, cost, str(op)), op
                    break
    shortlist_pool = [] if best else sorted(pool, key=lambda x: x[:3])[:shortlist]
    verified = best is not None
    # Training ranks complete programs. Selection breaks ties among the shortlist.
    for train_loss, cost, label, op in shortlist_pool:
        extents = _extents(op.layout, selection, max_elements)
        if extents is not None:
            if op in checked:
                score = checked[op]
            else:
                selected += 1
                score = _loss(op, selection, extents, max_elements)
            key = (score, train_loss, cost, label)
            if np.isfinite(score) and (best is None or key < best[0]):
                best = key, op
    if best is None:
        raise ValueError(
            "no finite compatible program; try varying lengths or increasing bounds"
        )
    if statistics is not None:
        statistics.update(
            compatible_candidates=len(candidates),
            guided=guide is not None,
            exact_tolerance=exact_tolerance,
            verified_early=verified,
            training_candidates=scored,
            selection_candidates=selected,
            training_loss=best[0][1],
            selection_loss=best[0][0],
        )
    return best[1]
