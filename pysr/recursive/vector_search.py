"""Bounded proposal search over shared vector transformations and pooled interactions."""

import numpy as np

from .expressions import PRIMITIVES, TENSOR_PRIMITIVES, VECTOR_OPS, Node, size


def call(op, *args):
    return Node("primitive", op, args)


def bind(tree, leaf):
    if tree.kind == "argument":
        return leaf
    return Node(tree.kind, tree.value, tuple(bind(c, leaf) for c in tree.children))


def scalar_wrappers(operators):
    """One primitive around a prospective scalar-valued call; reductions are identities."""
    return [
        (op, arity)
        for arity, names in operators.items()
        for op in names
        if op not in ("mean", "sum", "rank")
    ]


def propose(rows, operators, width, depth, maxsize, *, component_search=False):
    """Score complete predictions on training rows only. No fitted scalings or offsets."""
    pools = [p for p in operators.get(1, []) if p in ("mean", "sum")]
    binary = operators.get(2, [])
    wrappers = scalar_wrappers(operators)
    grouped = {}
    for a, b, y in rows:
        grouped.setdefault(len(a), []).append((a, b, y))
    batches = [
        tuple(np.stack(col) for col in zip(*group)) for group in grouped.values()
    ]
    target = np.concatenate([y.ravel() for _, _, y in batches])
    arg = Node("argument", 0)
    best = {}
    count = 0
    beam = [(arg, [(a, b) for a, b, _ in batches])]
    with np.errstate(all="ignore"):
        for level in range(depth + 1):
            ranked = []
            for parent, pairs in beam:
                for body, values in _extensions(
                    parent, pairs, pools, binary, operators, level
                ):
                    # Smallest possible full expression contains two copies and two calls.
                    if 2 * size(body, {}, (1,)) + 2 > maxsize:
                        continue
                    if any(not np.isfinite(x).all() for pair in values for x in pair):
                        continue
                    rank = np.inf
                    for op in binary:
                        terms = [PRIMITIVES[op][1](a, b) for a, b in values]
                        for pool in pools:
                            pred = np.concatenate(
                                [VECTOR_OPS[pool][1](v).ravel() for v in terms]
                            )
                            count += 1
                            loss = np.mean((pred - target) ** 2)
                            if component_search:
                                # Score the pooled expression as a possible argument in
                                # a larger scalar program, using only observed outputs.
                                for outer, arity in wrappers:
                                    fn = TENSOR_PRIMITIVES[outer][1]
                                    trial = np.mean(
                                        (fn(*([pred] * arity)) - target) ** 2
                                    )
                                    count += 1
                                    loss = min(loss, trial)
                            if not np.isfinite(loss):
                                continue
                            rank = min(rank, loss)
                            if len(best) >= width and loss >= max(best.values()):
                                continue
                            tree = call(
                                pool,
                                call(
                                    op,
                                    *(bind(body, Node("variable", i)) for i in (0, 1)),
                                ),
                            )
                            best[tree] = loss
                            if len(best) > width:
                                del best[max(best, key=best.get)]
                    if np.isfinite(rank):
                        ranked.append((rank, body, values))
            ranked.sort(key=lambda entry: (entry[0], size(entry[1], {}, (1,))))
            beam = [(body, values) for _, body, values in ranked[:width]]
    return sorted(best, key=best.get), count


def _extensions(parent, pairs, pools, binary, operators, level):
    if level == 0:
        yield parent, pairs
        return
    for pool in pools:
        for squared in [False, True] if "*" in binary else [False]:
            moment = call(pool, call("*", parent, parent) if squared else parent)
            summaries = [
                [VECTOR_OPS[pool][1](x * x if squared else x) for x in pair]
                for pair in pairs
            ]
            for rooted in [False, True] if "sqrt" in operators.get(1, []) else [False]:
                s = (
                    [[np.sqrt(v) for v in pair] for pair in summaries]
                    if rooted
                    else summaries
                )
                for op in binary:
                    yield (
                        call(op, parent, call("sqrt", moment) if rooted else moment),
                        [
                            [PRIMITIVES[op][1](x, v) for x, v in zip(pair, summary)]
                            for pair, summary in zip(pairs, s)
                        ],
                    )
