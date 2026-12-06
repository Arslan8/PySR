"""Search four anonymous output channels, then inspect the learned feature sharing."""

import argparse
import json
from pathlib import Path

import numpy as np

from pysr.recursive import RecursivePySRRegressor
from pysr.recursive.expressions import expand, render


def observations(n, seed, order):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(2, n, 2, 2))
    x = np.concatenate((a.reshape(n, 4), b.reshape(n, 4)), axis=1)
    return x[:, order], (a @ b).reshape(n, 4)


def fit_channels(train, selection, iterations):
    x, y = train
    v, target = selection
    models = []
    for channel in range(y.shape[1]):
        model = RecursivePySRRegressor(
            base_operators={2: ["+", "*"]},
            rounds=3,
            total_search_budget=iterations,
            random_state=channel,
            maxsize=16,
        )
        models.append(
            model.fit(x, y[:, channel], validation_data=(v, target[:, channel]))
        )
    return models


def product_terms(tree):
    """Read a sum of two-feature products without altering the search tree."""
    if tree.kind == "primitive" and tree.value == "+":
        left, right = map(product_terms, tree.children)
        if left is not None and right is not None:
            return left + right
    if (
        tree.kind == "primitive"
        and tree.value == "*"
        and all(child.kind == "variable" for child in tree.children)
    ):
        return [tuple(child.value for child in tree.children)]
    return None


def matrix_layout(trees, groups):
    """Try to explain frozen dot-product expressions with two consistent input grids."""
    terms = [product_terms(tree) for tree in trees]
    if not groups or any(pairs is None for pairs in terms):
        return None
    # Features in one operand row (or column) feed the same output channels.
    first = set(next(iter(groups)))
    rows = [g for g in groups if set(g) == first or first.isdisjoint(g)]
    cols = [g for g in groups if g not in rows]
    channels = list(range(len(trees)))
    for axis in (rows, cols):
        if len(axis) < 2 or sorted(c for g in axis for c in g) != channels:
            return None
    cells = []
    products = {}
    for i, row in enumerate(rows):
        cells.append([])
        for j, col in enumerate(cols):
            common = set(row).intersection(col)
            if len(common) != 1:
                return None
            channel = common.pop()
            cells[i].append(channel)
            pairs = {}
            for a, b in terms[channel]:
                if b in groups[row]:
                    a, b = b, a
                if a not in groups[row] or b not in groups[col] or a in pairs:
                    return None
                pairs[a] = b
            if set(pairs) != set(groups[row]) or sorted(pairs.values()) != sorted(
                groups[col]
            ):
                return None
            products[i, j] = pairs

    # Pick an arbitrary inner-axis order at the first cell and propagate it.
    first_left = sorted(products[0, 0])
    first_right = [products[0, 0][a] for a in first_left]
    left = []
    for i in range(len(rows)):
        inverse = {b: a for a, b in products[i, 0].items()}
        left.append([inverse[b] for b in first_right])
    right = [[products[0, j][a] for j in range(len(cols))] for a in first_left]
    for i, row in enumerate(left):
        for j in range(len(cols)):
            if any(products[i, j][a] != right[k][j] for k, a in enumerate(row)):
                return None
    return {"left_features": left, "right_features": right, "output_channels": cells}


def inspect_models(models):
    """Group features by which output expressions depend on them; ignore axis labels."""
    supports = {}
    trees = []
    for channel, model in enumerate(models):
        tree = expand(
            model.equations_[0]["tree"],
            model.operator_library_,
            model.config["max_expanded_size"],
        )
        trees.append(tree)
        for feature in {node.value for node in tree.walk() if node.kind == "variable"}:
            supports.setdefault(feature, []).append(channel)
    groups = {}
    for feature, outputs in sorted(supports.items()):
        groups.setdefault(tuple(outputs), []).append(feature)
    return {
        "equations": [render(tree, aliases={}) for tree in trees],
        "shared_inputs": [
            {"inputs": group, "outputs": list(outputs)}
            for outputs, group in sorted(groups.items())
        ],
        "inferred_layout": matrix_layout(trees, groups),
    }


def run(directory, iterations=150):
    order = np.random.default_rng(7).permutation(8)
    train = observations(320, 0, order)
    selection = observations(128, 1, order)
    models = fit_channels(train, selection, iterations)
    directory.mkdir(parents=True, exist_ok=True)
    for i, model in enumerate(models):
        model.save(directory / f"channel-{i}")
    report = evaluate_run(models, order)
    (directory / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def evaluate_run(models, order):
    structure = inspect_models(models)
    test_x, test_y = observations(512, 2, order)
    predictions = np.column_stack([model.predict(test_x) for model in models])
    errors = predictions - test_y
    layout = structure["inferred_layout"]
    layout_error = None
    if layout is not None:
        reconstructed = (
            test_x[:, layout["left_features"]] @ test_x[:, layout["right_features"]]
        )
        layout_error = float(
            np.max(np.abs(reconstructed - test_y[:, layout["output_channels"]]))
        )
    return {
        "layout_max_test_error": layout_error,
        **structure,
        "mse": float(np.mean(errors**2)),
        "per_channel_max_error": np.max(np.abs(errors), axis=0).tolist(),
        "test_examples": len(test_x),
        "feature_permutation": order.tolist(),
        "iterations": sum(
            e["iterations"] for m in models for e in m.discovery_history_
        ),
        "evaluations": sum(
            e["evaluations"] for m in models for e in m.discovery_history_
        ),
        "fit_seconds": sum(m.elapsed_seconds_ for m in models),
        "versions": models[0].versions_,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--iterations",
        type=int,
        default=150,
        help="total search iterations per output channel",
    )
    args = parser.parse_args()
    run(args.output, args.iterations)
