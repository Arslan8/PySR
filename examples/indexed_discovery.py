"""Discover a single indexed rule from flat observations, then freeze and test it."""

import numpy as np

from pysr.recursive.indexed import fit_indexed_operator


def samples(shapes, seed):
    rng = np.random.default_rng(seed)
    for m, k, n in shapes:
        for _ in range(4):
            a, b = rng.normal(size=(m, k)), rng.normal(size=(k, n))
            yield a.ravel(), b.ravel(), (a @ b).ravel()


def main():
    program = fit_indexed_operator(
        samples([(2, 3, 5), (3, 2, 4)], 0), validation_data=samples([(4, 3, 2)], 1)
    )
    print(program)
    for shape in [(3, 4, 2), (5, 7, 3), (1, 6, 4)]:
        errors = []
        for a, b, y in samples([shape], 2):
            errors.extend(program.predict_flat(a, b, output_length=y.size) - y)
        print(shape, "max absolute error", np.max(np.abs(errors)))


if __name__ == "__main__":
    main()
