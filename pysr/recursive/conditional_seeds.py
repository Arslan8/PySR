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


def _branch_trials(selected, operators):
    leaves = [n for n in selected if n.kind == "variable"]
    for inner in selected:
        if not inner.children:
            continue
        for op in operators.get(1, ()):
            yield Node("primitive", op, (inner,))
        for leaf in leaves:
            for op in operators.get(2, ()):
                yield Node("primitive", op, (inner, leaf))
                yield Node("primitive", op, (leaf, inner))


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
    provenance = {
        n: {"kind": "archive", "sources": [source]} for n, source in sources.items()
    }
    for n, parents in mutations.items():
        provenance.setdefault(n, {"kind": "primitive_mutation", "sources": parents})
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
    base_count = len(selected)
    branch_trials = 0
    known = set(selected)
    for term in _branch_trials(selected.copy(), config["base_operators"]):
        if branch_trials >= config["conditional_branch_trials"]:
            break
        if term in known:
            continue
        known.add(term)
        if (
            sum(1 for _ in term.walk()) + 3 > config["maxsize"]
            or size(term, library) + 3 > config["max_expanded_size"]
        ):
            continue
        branch_trials += 1
        pred = evaluate(term, X, library)
        if np.isfinite(pred).all():
            selected.append(term)
            values.append(pred)
            parents = dict.fromkeys(
                parent
                for child in term.children
                for parent in provenance[child]["sources"]
            )
            provenance[term] = {"kind": "branch_trial", "sources": list(parents)}
    extra_tests = min(
        config["conditional_predicate_trials"], len(selected) - base_count
    )
    predicate_count = base_count + extra_tests
    ranked = []
    masks = 0
    if values:
        with np.errstate(over="ignore", invalid="ignore"):
            errors = (np.asarray(values, dtype=float) - y) ** 2
        scale = float(np.var(y.astype(float))) or 1.0
        for pred, test in zip(values[:predicate_count], selected[:predicate_count]):
            positive = pred > 0
            if not positive.any() or positive.all():
                continue
            masks += 1
            # Keep the original branch pair available when a larger pair
            # violates a size bound or loses under the complexity penalty.
            pos = errors[:, positive].sum(axis=1)
            neg = errors[:, ~positive].sum(axis=1)
            pairs = dict.fromkeys(
                (int(np.argmin(pos[:count])), int(np.argmin(neg[:count])))
                for count in (base_count, len(selected))
            )
            best = None
            for a, b in pairs:
                if a == b:
                    continue
                tree = Node(
                    "primitive", "where_positive", (test, selected[a], selected[b])
                )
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
                    proposal = (score, tree.key, tree, loss)
                    if best is None or proposal[:2] < best[:2]:
                        best = proposal
            if best is not None:
                ranked.append(best)
    proposals = sorted(ranked, key=lambda item: item[:2])[:4]
    return [t for _, _, t, _ in proposals], {
        "rows": len(y),
        "fragments_evaluated": evaluated,
        "partitions_evaluated": masks,
        "branch_trials": branch_trials,
        "extra_predicates": extra_tests,
        "proposals": [
            {
                "id": key,
                "expression": render(tree),
                "training_loss": loss,
                "fragments": [provenance[c] for c in tree.children],
            }
            for _, key, tree, loss in proposals
        ],
        "seconds": time.monotonic() - started,
    }
