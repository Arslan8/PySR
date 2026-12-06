"""Compile pinned upstream functions and checkpoint numerical recovery experiments."""

import argparse
import io
import json
import os
import subprocess
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from pysr.recursive import RecursivePySRRegressor

SOURCE_REV = "2a3dc4b7bf2507120f7378a7b2fde73185e0c325"
HERE = Path(__file__).resolve().parent
TASKS = {
    "norm2": (2, "Vector2<float>::length_squared()"),
    "dot2": (4, "Vector2<float>::operator*(Vector2 const&)"),
    "cross2": (4, "Vector2<float>::operator%(Vector2 const&)"),
    "average2": (2, "AverageFilter<float,float,5>::apply, second sample after reset"),
    "average5": (5, "AverageFilter<float,float,5>::apply, fifth sample after reset"),
}
CONFIG = {
    "base_operators": {2: ["+", "-", "*", "/"]},
    "rounds": 3,
    "total_search_budget": 36,
    "maxsize": 20,
    "precision": 32,
    "random_state": 7,
}


def git(path, *args):
    return subprocess.check_output(["git", "-C", path, *args], text=True).strip()


def build(source, directory):
    if git(source, "rev-parse", "HEAD") != SOURCE_REV or git(
        source, "status", "--porcelain", "--", "libraries"
    ):
        raise ValueError(
            "use a clean libraries directory at the pinned ArduPilot revision"
        )
    path = directory / "probe"
    subprocess.run(
        [
            "g++",
            "-std=gnu++17",
            "-O2",
            "-ffp-contract=off",
            "-ffunction-sections",
            "-fdata-sections",
            "-D__AP_LINE__=__LINE__",
            "-DCONFIG_HAL_BOARD=3",
            "-DCONFIG_HAL_BOARD_SUBTYPE=-1",
            f"-I{source}/libraries",
            HERE / "probe.cpp",
            source / "libraries/AP_Math/vector2.cpp",
            "-Wl,--gc-sections",
            "-o",
            path,
        ],
        check=True,
    )
    return path


def observe(probe, task, X):
    stream = io.StringIO()
    np.savetxt(stream, X, fmt="%.9g")
    values = subprocess.check_output([probe, task], input=stream.getvalue(), text=True)
    y = np.array(values.splitlines(), dtype=np.float32)
    if y.shape != (len(X),) or not np.isfinite(y).all():
        raise ValueError("invalid oracle observations")
    return y


def run_task(probe, task, output):
    n = TASKS[task][0]

    def sample(seed, count, bound):
        return (
            np.random.default_rng(seed)
            .uniform(-bound, bound, (count, n))
            .astype("float32")
        )

    X, V = sample(71, 192, 2), sample(72, 96, 2)
    model = RecursivePySRRegressor(**CONFIG)
    model.fit(X, observe(probe, task, X), validation_data=(V, observe(probe, task, V)))
    model.save(output)
    model = RecursivePySRRegressor.load(output)
    metrics = {}
    for name, T in [
        ("interpolation", sample(73, 512, 2)),
        ("wider_range", sample(74, 512, 15)),
        (
            "edges",
            np.vstack(
                [np.zeros(n), np.eye(n), -np.eye(n), np.ones(n), -np.ones(n)]
            ).astype("float32"),
        ),
    ]:
        y = observe(probe, task, T)
        pred = model.predict(T)
        err = pred.astype(float) - y
        valid = np.isfinite(err)
        metrics[name] = {
            "rows": len(T),
            "invalid": int(sum(~valid)),
            "rmse": float(np.sqrt(np.mean(err**2))) if valid.all() else None,
            "max_abs": float(np.max(np.abs(err))) if valid.all() else None,
            "agrees": bool(np.allclose(pred, y, rtol=2e-5, atol=2e-5)),
        }
    return {
        "status": "sample_agreement"
        if all(v["agrees"] for v in metrics.values())
        else "mismatch",
        "equation": model.format_model(),
        "metrics": metrics,
        "versions": model.versions_,
        "evaluations": sum(r["evaluations"] for r in model.discovery_history_),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.source.resolve()
    probe = build(source, args.out.resolve())
    manifest = {
        "source": SOURCE_REV,
        "compiler": subprocess.check_output(
            ["g++", "--version"], text=True
        ).splitlines()[0],
        "harness_sha256": sha256((HERE / "probe.cpp").read_bytes()).hexdigest(),
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "learner_tree": git(HERE, "rev-parse", "HEAD:pysr"),
        "config": CONFIG,
    }
    manifest = json.loads(json.dumps(manifest))
    file = args.out / "manifest.json"
    if file.exists() and json.loads(file.read_text()) != manifest:
        raise ValueError("run configuration changed; use a new output directory")
    file.write_text(json.dumps(manifest, indent=2) + "\n")

    def log(event):
        with (args.out / "progress.jsonl").open("a") as stream:
            print(json.dumps(event), file=stream, flush=True)
            os.fsync(stream.fileno())
        print(event, flush=True)

    for task in args.tasks:
        directory = args.out / task
        checkpoint = directory / "result.json"
        if checkpoint.exists():
            log({"task": task, "event": "already_checkpointed"})
            continue
        directory.mkdir(exist_ok=True)
        log({"task": task, "event": "started"})
        start = perf_counter()
        try:
            result = run_task(probe, task, directory)
        except Exception as exc:
            log({"task": task, "event": "error", "error": repr(exc)})
            raise
        result.update(
            task=task, upstream_function=TASKS[task][1], seconds=perf_counter() - start
        )
        tmp = directory / "result.tmp"
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tmp.replace(checkpoint)
        log(
            {
                "task": task,
                "event": "checkpoint",
                "status": result["status"],
                "equation": result["equation"],
            }
        )


if __name__ == "__main__":
    main()
