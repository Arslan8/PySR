"""Bounded subtree mining over complete, validation-scored model candidates."""

from collections import Counter

from .expressions import abstract, cost, definition


def mine(
    rows,
    library,
    primitives,
    precision,
    *,
    max_arity,
    max_depth,
    max_proposals,
    max_expanded_size,
    subtree_limit=12,
):
    groups = {}
    seen = set()
    for row in rows:
        tree = row["tree"]
        if tree in seen:
            continue
        seen.add(tree)
        for subtree in tree.walk():
            nodes = list(subtree.walk())
            if not 3 <= len(nodes) <= subtree_limit:
                continue
            body, binding = abstract(subtree)
            if not 1 <= len(binding) <= max_arity:
                continue
            # Permit useful repeated slots (e.g. a*a), exclude plain renamings.
            savings = cost(body) - 1 - len(binding)
            if savings <= 0:
                continue
            entry = groups.setdefault(body, (set(), Counter(), {}))
            entry[0].add(binding)
            entry[1][row["id"]] += 1
            entry[2][row["id"]] = row["loss"]
    proposals = []
    for body, (bindings, counts, losses) in groups.items():
        arity = len(next(iter(bindings)))
        d = definition(body, arity, library, primitives, precision)
        if (
            d.name in library
            or d.depth > max_depth
            or d.expanded_size > max_expanded_size
        ):
            continue
        # Equal-size exact occurrences cannot be proper ancestors of each other.
        support = max(len(bindings), max(counts.values()))
        evidence = {
            "sources": sorted(counts),
            "occurrences": dict(counts),
            "bindings": sorted(bindings),
            "independent_support": support,
            "best_source_loss": min(losses.values()),
        }
        gain = (cost(body) - 1 - arity) * support - d.definition_cost
        rank = (gain, support, -min(losses.values()), min(len(counts), 3), d.name)
        proposals.append((rank, d, evidence))
    return sorted(proposals, key=lambda p: p[0], reverse=True)[:max_proposals]
