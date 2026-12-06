"""Exhaustive finite-domain checks, plus stateful sequence recovery from native outputs."""

import argparse
import io
import itertools
import json
import subprocess
from pathlib import Path

import numpy as np
from run import SOURCE_REV, TASKS, build, observe

from pysr.recursive import RecursivePySRRegressor
from pysr.recursive.history import InputHistoryModel, fit_input_history


def capture(exe, sequences):
    data = io.StringIO()
    for seq in sequences:
        data.write("r\n")
        for x in seq:
            data.write(f"x {x:.9g}\n")
    out = subprocess.check_output([exe], input=data.getvalue(), text=True)
    values = np.asarray(out.splitlines(), dtype=np.float32)
    if len(values) != sum(map(len, sequences)) or not np.isfinite(values).all():
        raise ValueError("incomplete or invalid stream")
    return list(
        zip(sequences, np.split(values, np.cumsum(list(map(len, sequences)))[:-1]))
    )


def metrics(pred, expected):
    err = np.abs(pred - expected)
    return {
        "observations": len(err),
        "max_abs": float(np.max(err)),
        "failures": int(np.sum(~np.isclose(pred, expected, atol=2e-5, rtol=2e-5))),
    }


def main(source, scalar_run, out):
    out.mkdir(parents=True, exist_ok=True)
    source = source.resolve()
    scalar = build(source, out)

    def checkpoint(name, payload):
        dest = out / (name + ".json")
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        tmp.replace(dest)
        with (out / "progress.jsonl").open("a") as log:
            print(json.dumps({"checkpoint": name, "source": SOURCE_REV}), file=log)

    all_scalar = {}
    for task, (arity, _) in TASKS.items():
        model = RecursivePySRRegressor.load(scalar_run / task)
        x = np.array(
            list(itertools.product(range(-3, 4), repeat=arity)), dtype=np.float32
        )
        all_scalar[task] = metrics(model.predict(x), observe(scalar, task, x))
    checkpoint("scalar_grid", all_scalar)
    exe = out / "stream_probe"
    subprocess.run(
        [
            "g++",
            "-std=gnu++17",
            "-O2",
            "-ffp-contract=off",
            "-D__AP_LINE__=__LINE__",
            "-DCONFIG_HAL_BOARD=3",
            "-DCONFIG_HAL_BOARD_SUBTYPE=-1",
            f"-I{source}/libraries",
            Path(__file__).with_name("stream_probe.cpp"),
            "-o",
            exe,
        ],
        check=True,
    )

    def episodes(seed, n, low, high, scale):
        rng = np.random.default_rng(seed)
        return capture(
            exe,
            [
                rng.uniform(-scale, scale, rng.integers(low, high + 1)).astype(
                    np.float32
                )
                for _ in range(n)
            ],
        )

    model, trace = fit_input_history(
        episodes(221, 48, 14, 40, 2), validation_data=episodes(222, 24, 14, 40, 2)
    )
    checkpoint("stream_model", {"rules": model.rules, "selection": trace})
    model = InputHistoryModel(
        tuple(
            tuple(r)
            for r in json.loads((out / "stream_model.json").read_text())["rules"]
        )
    )

    def score(episodes):
        return metrics(
            np.concatenate([model.predict(x) for x, _ in episodes]),
            np.concatenate([y for _, y in episodes]),
        )

    seq = np.array(
        list(itertools.product((-1.0, 0.0, 1.0), repeat=8)), dtype=np.float32
    )
    checkpoint(
        "stream_eval",
        {
            "order": len(model.rules),
            "exhaustive": score(capture(exe, seq)),
            "long_streams": score(episodes(223, 64, 128, 256, 20)),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "scalar-run", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    main(args.source, args.scalar_run, args.out.resolve())
