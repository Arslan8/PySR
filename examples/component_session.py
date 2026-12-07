"""Run twice: python examples/component_session.py DIRECTORY donor|recipient."""

import argparse
import hashlib
import json
from time import perf_counter

import numpy as np

from pysr import PySRRegressor
from pysr.components import RecoverySession


def example(directory, task):
    session = RecoverySession.open_or_create(
        directory, target_id="example-target-v1", metadata={"architecture": "example"}
    )
    donor = task == "donor"
    seed = 1 if donor else 2
    config = {
        "operators": {2: ["+", "*"] if donor else ["*"]},
        "model_selection": "accuracy",
        "niterations": 25,
        "populations": 4,
        "population_size": 32,
        "ncycles_per_iteration": 60,
        "maxsize": 7,
        "precision": 32,
        "deterministic": True,
        "random_state": seed,
        "parallelism": "serial",
        "progress": False,
        "verbosity": 0,
        "temp_equation_file": True,
    }
    run = session.begin_run(config=config, seed=seed)
    features = 2 if donor else 3

    def samples(n, rng):
        x = rng.normal(size=(n, features)).astype("float32")
        y = (
            x[:, 0] ** 2 + x[:, 1] ** 2
            if donor
            else (x[:, 0] * x[:, 1]) ** 2 + x[:, 2] ** 2
        )
        return x, y

    x, y = samples(128, np.random.default_rng(1))
    programs = [] if donor else session.select_components(precision=32, arity=2)
    if not donor and not programs:
        raise ValueError("run the donor first")
    m = PySRRegressor(**config).fit(x, y, components=programs)
    c = m.export_component(task)
    fingerprint = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()
    session.add(c, run_id=run, task_id=task, data_fingerprint=fingerprint)
    # Application measurements after storage. These do not gate retention or reuse.
    x, y = samples(256, np.random.default_rng(384))
    start = perf_counter()
    (c,) = session.select_components([c.id])
    read = perf_counter() - start
    start = perf_counter()
    values = c.evaluate_julia(x)
    first = perf_counter() - start
    start = perf_counter()
    for _ in range(20):
        c.evaluate_julia(x)
    warm = (perf_counter() - start) / 20
    print(
        json.dumps(
            {
                "task": task,
                "program": c.id,
                "equation": str(m.get_best().equation),
                "guesses": m.guesses,
                "artifact_read_seconds": read,
                "first_batch_seconds": first,
                "warm_batch_seconds": warm,
                "max_error": float(np.max(abs(y - values))),
                "predict_error": float(np.max(abs(y - m.predict(x)))),
                "dependency_ids": c.manifest["definitions"][c.id]["dependencies"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("task", choices=["donor", "recipient"])
    args = parser.parse_args()
    example(args.directory, args.task)
