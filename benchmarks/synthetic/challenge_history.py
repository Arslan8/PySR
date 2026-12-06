"""Challenge frozen synthetic vector models. No fitting or candidate selection."""

import argparse
import json
from pathlib import Path

import numpy as np
from vector_history import generator

from pysr.recursive import VectorAffineHistoryRegressor, challenge_callable


def run(directory):
    rows = []
    for record in json.loads((directory / "results.json").read_text()):
        seed, family = record["seed"], record["family"]
        products = bool(record["max_product_trials"])
        name = f"{family}-{seed}-{products}"
        model = VectorAffineHistoryRegressor.load(directory / name)
        function, reset, _ = generator(seed, family)
        report = challenge_callable(
            function,
            reset=reset,
            predict=model.predict,
            bounds=[(-1, 1)] * 2,
            seed=90300 + seed,
            episodes=12,
            length=64,
            atol=1e-10,
        )
        witness = report["witness"]
        if witness:
            reset()
            x = np.array(witness["inputs"])
            for row in x:
                observed = function(*row)
            j = witness["channel"]
            predicted = model.predict(x)[-1, j]
            assert observed[j] == witness["observed"]
            assert np.isclose(predicted, witness["predicted"], atol=1e-14, rtol=1e-14)
            assert abs(predicted - observed[j]) > report["atol"]
        rows.append({"model": name, **report})
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("result", type=Path)
    args = p.parse_args()
    args.result.write_text(
        json.dumps(run(args.directory), indent=2, allow_nan=False) + "\n"
    )
