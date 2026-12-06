"""Fit conditional seeds from archived expression fragments using training rows."""

import time
from itertools import islice

import numpy as np

from .expressions import Node, description_length, evaluate, render, size


def _mutations(leaves, operators):
    for a in leaves:
        for b in leaves if operators.get(2) else (a,):
            for op in operators.get(2, ()):
                yield Node("primitive", op, (a, b))
            if a == b:
                for op in operators.get(1, ()):
                    yield Node("primitive", op, (a,))


def conditional_seeds(archive, X, y, active, library, config, seed):
    started = time.monotonic()
    limit = config["conditional_seed_pool"]
    sources = {}
    for row in archive:
        for node in row["tree"].walk():
            sources.setdefault(node, row["id"])

    # Prefer small subtrees and break ties by their best source's archive order.
    ordered = sorted(sources, key=lambda n: sum(1 for _ in n.walk()))
    # Reserve half the effort for one primitive mutation of archived feature
    # leaves. Cycle through operators for each pair so one operator cannot
    # consume the whole budget. Leave the remaining slots for archived trees.
    mutations = {}
    if config["conditional_seed_mutations"]:
        leaves = [n for n in ordered if n.kind == "variable"]
        mutations = {
            term: tuple(sources[arg] for arg in term.children)
            for term in islice(_mutations(leaves, config["base_operators"]), limit // 2)
        }
        ordered = list(dict.fromkeys([*leaves[: limit // 2], *mutations, *ordered]))
    selected = []
    values = []
    if len(y) > 512:
        ix = np.random.default_rng(seed).choice(len(y), 512, replace=False)
        X, y = X[ix], y[ix]
    evaluated = 0
    for node in ordered:
        if any(n.kind == "learned" and n.value not in active for n in node.walk()):
            continue
        if size(node, library) > config["max_expanded_size"]:
            continue
        if evaluated == limit:
            break
        evaluated += 1
        pred = evaluate(node, X, library)
        if np.isfinite(pred).all():
            selected.append(node)
            values.append(pred)
    ranked = []
    masks = 0
    if values:
        with np.errstate(over="ignore", invalid="ignore"):
            errors = (np.asarray(values, dtype=float) - y) ** 2
        scale = float(np.var(y.astype(float))) or 1.0
        for pred, test in zip(values, selected):
            positive = pred > 0
            if not positive.any() or positive.all():
                continue
            masks += 1
            # With a fixed partition the two branch sums can be minimized independently.
            pos = errors[:, positive].sum(axis=1)
            neg = errors[:, ~positive].sum(axis=1)
            a, b = int(np.argmin(pos)), int(np.argmin(neg))
            if a == b:
                continue
            tree = Node("primitive", "where_positive", (test, selected[a], selected[b]))
            if (
                sum(1 for _ in tree.walk()) > config["maxsize"]
                or size(tree, library) > config["max_expanded_size"]
            ):
                continue
            loss = float((pos[a] + neg[b]) / len(y) / scale)
            if np.isfinite(loss):
                score = loss + config["complexity_penalty"] * description_length(
                    [tree], library
                )
                ranked.append((score, tree.key, tree, loss))
    proposals = sorted(ranked, key=lambda item: item[:2])[:4]
    return [t for _, _, t, _ in proposals], {
        "rows": len(y),
        "fragments_evaluated": evaluated,
        "partitions_evaluated": masks,
        "proposals": [
            {
                "id": key,
                "expression": render(tree),
                "training_loss": loss,
                "fragments": [
                    {"kind": "archive", "sources": [sources[c]]}
                    if c in sources
                    else {"kind": "primitive_mutation", "sources": mutations[c]}
                    for c in tree.children
                ],
            }
            for _, key, tree, loss in proposals
        ],
        "seconds": time.monotonic() - started,
    }
