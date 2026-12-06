"""Fit and exhaustively check autonomous rollouts of the upstream two-pole filter."""

import argparse
import ctypes as ct
import itertools
import json
from pathlib import Path

import numpy as np
from domain_eval import metrics
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.callable import recover_callable
from pysr.recursive.history import FeedbackHistoryModel, InputHistoryModel


def execute(source, out):
    bind = compile_library(
        source, out, "Filter/LowPassFilter2p.cpp", "feedback_probe.cpp"
    )
    paths = source / "libraries"
    make = bind("create_filter", ct.c_void_p, ct.c_float, ct.c_float)
    apply = bind("apply_filter", ct.c_float, ct.c_void_p, ct.c_float)
    reset = bind("reset_filter", None, ct.c_void_p)
    destroy = bind("destroy_filter", None, ct.c_void_p)
    for cutoff in [0, 5, 20, 50]:
        directory = out / f"cutoff-{cutoff}"
        run_config(cutoff, directory, make, apply, reset, destroy, paths)
        with (out / "progress.jsonl").open("a") as log:
            print(
                (directory / "result.json").read_text().strip().replace("\n", " "),
                file=log,
            )


def run_config(cutoff, directory, make, apply, reset, destroy, paths):
    obj = make(100, cutoff)
    try:

        def sample(x):
            return apply(obj, x)

        recover_callable(
            sample,
            [(-2, 2)],
            source=paths / "Filter/LowPassFilter2p.cpp",
            output=directory,
            reset=lambda: reset(obj),
            training=32,
            selection=16,
            episode_length=64,
            max_order=6,
            feedback=True,
        )
        saved = json.loads((directory / "history.json").read_text())
        init = InputHistoryModel(tuple(tuple(row) for row in saved["rules"]))
        model = (
            FeedbackHistoryModel(init, tuple(saved["recurrence"]))
            if "recurrence" in saved
            else init
        )

        def check(episodes):
            truth = []
            pred = []
            for xs in episodes:
                reset(obj)
                truth.extend(sample(x) for x in xs)
                pred.extend(model.predict(xs))
            return metrics(np.array(pred), np.array(truth))

        rng = np.random.default_rng(582)
        result = {
            "source": SOURCE_REV,
            "sample_hz": 100,
            "cutoff_hz": cutoff,
            "model": type(model).__name__,
            "order": len(init.rules),
            "grid": check(itertools.product((-1.0, 0.0, 1.0), repeat=8)),
            "long": check(rng.uniform(-10, 10, (32, 256)).astype(np.float32)),
        }
        (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result, flush=True)
    finally:
        destroy(obj)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    execute(args.source.resolve(), args.out.resolve())
