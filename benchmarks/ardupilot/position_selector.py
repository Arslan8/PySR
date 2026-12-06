"""Identify the native selector's request mask and observation routing by intervention."""

import argparse
import gzip
import json
from itertools import product
from pathlib import Path

import numpy as np
from covariance_input import definition
from native import compile_library


def source_adapter(source, inventory):
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as f:
        entry = next(
            e
            for e in map(json.loads, f)
            if e["signature"] == "NavEKF2_core::SelectVelPosFusion()"
        )
    text = Path(__file__).with_suffix(".cpp.in").read_text()
    return text.replace("@BODY@", definition(source, entry).decode()), entry[
        "body_hash"
    ]


def oracle(source, inventory, out):
    text, digest = source_adapter(source, inventory)
    out.mkdir(parents=True, exist_ok=True)
    wrapper = out.resolve() / "select.cpp"
    wrapper.write_text(text)
    bind = compile_library(
        source,
        out,
        (),
        wrapper,
        extra_flags=(
            "-DAP_INTERNALERROR_ENABLED=0",
            "-DAPM_BUILD_DIRECTORY=APM_BUILD_ArduCopter",
        ),
    )
    a = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    fn = bind("select_pv", None, a, a, a)

    def select(r, values):
        r = np.ascontiguousarray(r, dtype=float)
        values = np.ascontiguousarray(values, dtype=float)
        if r.shape != (7,) or values.shape != (14,):
            raise ValueError("invalid selector inputs")
        y = np.empty(11)
        fn(r, values, y)
        return y

    return select, digest


def learn(run):
    symbols = np.arange(14, dtype=float) + 100
    # Binary search on positive float64 bit patterns, including both adjacent boundary values.
    lo, hi = np.array([0.001, 0.02]).view(np.int64)

    def delayed(bits):
        return bool(
            run([0, 1, 1, 1, 0, np.int64(bits).view(np.float64), 0], symbols)[1]
        )

    if not delayed(lo) or delayed(hi):
        raise ValueError("time cutoff outside search range")
    while hi - lo > 1:
        mid = lo + (hi - lo) // 2
        if delayed(mid):
            lo = mid
        else:
            hi = mid
    cutoff = float(hi.view(np.float64))
    rules = []
    lookup = []
    for mode, gps, hgt, mag, prev, fast, config in product(
        range(2), range(2), range(2), range(2), range(2), range(2), range(3)
    ):
        y = run([mode, gps, hgt, mag, prev, 0.002 if fast else 0.01, config], symbols)
        route = [
            int(y[0]),
            int(y[1]),
            *[int(np.flatnonzero(symbols == v).item()) for v in y[2:8]],
            *map(int, y[8:]),
        ]
        if route not in rules:
            rules.append(route)
        lookup.append(rules.index(route))
    return {"dt_boundary": cutoff, "rules": rules, "lookup": lookup}


def with_hold_expression(model, tree):
    """Remove stored-position routing from the table; execute the searched gate."""
    from pysr.recursive.expressions import evaluate

    rules = []
    for original in model["rules"]:
        row = list(original)
        if row[5:7] == [11, 12]:
            row[5:7] = [3, 4]
            row[0] &= ~2
        rules.append(row)

    def hold(r):
        features = np.array([[*r[:5], r[5] < model["dt_boundary"], r[6]]], dtype=float)
        return bool(evaluate(tree, features, {})[0] > 0.5)

    return {**model, "rules": rules, "hold": hold}


def predict(r, values, model):
    mode, gps, hgt, mag, prev, dt, config = r
    key = 0
    for bit in (mode, gps, hgt, mag, prev, dt < model["dt_boundary"]):
        key = 2 * key + int(bit)
    route = model["rules"][model["lookup"][3 * key + int(config)]]
    output = np.r_[route[:2], np.asarray(values)[route[2:8]], route[8:]]
    if "hold" in model and model["hold"](r):
        output[0] = int(output[0]) | 2
        output[5:7] = values[11:13]
    return output


def assess(args):
    run, digest = oracle(args.source, args.inventory, args.out / "native")
    path = args.out / "results.json"
    model = json.loads(path.read_text())["model"] if args.replay else learn(run)
    rng = np.random.default_rng(6110)
    bad = skips = updates = 0
    cutoff = model["dt_boundary"]
    for i in range(4096):
        dt = rng.choice(
            [
                np.nextafter(cutoff, 0),
                cutoff,
                np.nextafter(cutoff, 1),
                rng.uniform(0.001, 0.02),
            ]
        )
        r = [*rng.integers(2, size=5), dt, rng.integers(3)]
        values = rng.normal(size=14)
        y = run(r, values)
        z = predict(r, values, model)
        bad += int(not np.array_equal(y, z))
        updates += int(y[0] != 0)
        skips += int(y[1])
    report = {
        "body_hash": digest,
        "model": model,
        "seed": 6110,
        "cases": 4096,
        "failures": bad,
        "requested": updates,
        "deferred": skips,
    }
    if args.replay:
        if json.loads(path.read_text()) != report:
            raise ValueError("different replay")
    else:
        path.write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "model"})
    if bad or not skips or not updates:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "inventory", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--replay", action="store_true")
    assess(p.parse_args())
