"""Hand two actual compiled ArduPilot callables to the recovery API."""

import argparse
import ctypes as ct
import itertools
import json
from pathlib import Path

import numpy as np
from domain_eval import metrics
from native import compile_library
from run import CONFIG, SOURCE_REV

from pysr.recursive import RecursivePySRRegressor
from pysr.recursive.callable import recover_callable


def execute(source, out):
    bind = compile_library(source, out, "AP_Math/vector2.cpp", "callable_probe.cpp")
    paths = source / "libraries"
    squared = bind("squared_length", ct.c_float, ct.c_float, ct.c_float)
    bounded = recover_callable(
        squared,
        [(-2, 2)] * 2,
        source=paths / "AP_Math/vector2.cpp",
        output=out / "norm2",
        estimator=RecursivePySRRegressor(**CONFIG),
    )
    grid = np.array(list(itertools.product(range(-3, 4), repeat=2)), dtype=np.float32)
    norm_result = metrics(
        bounded.predict(grid), np.array([squared(*row) for row in grid])
    )
    apply = bind("apply_average", ct.c_float, ct.c_void_p, ct.c_float)
    reset = bind("reset_average", None, ct.c_void_p)
    destroy = bind("destroy_average", None, ct.c_void_p)
    obj = bind("create_average", ct.c_void_p)()
    try:

        def apply_sample(x):
            return apply(obj, x)

        history = recover_callable(
            apply_sample,
            [(-2, 2)],
            source=paths / "Filter/AverageFilter.h",
            reset=lambda: reset(obj),
            training=48,
            selection=24,
            episode_length=32,
            output=out / "average",
        )
        preds = []
        truth = []
        for episode in itertools.product((-1.0, 0.0, 1.0), repeat=8):
            reset(obj)
            preds.extend(history.predict(episode))
            truth.extend(apply_sample(x) for x in episode)
        avg_result = metrics(np.array(preds), np.array(truth))
    finally:
        destroy(obj)
    result = {
        "source": SOURCE_REV,
        "norm2": norm_result,
        "average": avg_result,
        "equation": bounded.format_model(),
        "memory_order": len(history.rules),
    }
    (out / "checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    execute(args.source.resolve(), args.out.resolve())
