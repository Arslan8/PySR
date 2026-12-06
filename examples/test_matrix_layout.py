import numpy as np
from matrix_discovery import matrix_layout

from pysr.recursive.expressions import Node


def dot(*pairs):
    products = [
        Node("primitive", "*", tuple(Node("variable", i) for i in pair))
        for pair in pairs
    ]
    return Node("primitive", "+", tuple(products))


def test_layout_requires_consistent_inner_axis():
    groups = {(0, 1): [2, 3], (0, 2): [0, 6], (1, 3): [1, 4], (2, 3): [5, 7]}
    trees = [
        dot((2, 0), (3, 6)),
        dot((4, 3), (2, 1)),
        dot((6, 5), (7, 0)),
        dot((5, 4), (1, 7)),
    ]
    layout = matrix_layout(trees, groups)
    x = np.arange(8)
    result = x[layout["left_features"]] @ x[layout["right_features"]]
    np.testing.assert_array_equal(
        result, np.array([18, 14, 30, 27])[layout["output_channels"]]
    )
    # Same input supports, different pairing in only the last cell.
    trees[-1] = dot((5, 1), (4, 7))
    assert matrix_layout(trees, groups) is None
