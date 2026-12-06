"""Compare joint and per-output learning on resettable vector-valued callables."""

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np

from pysr.recursive.finite_stream import StreamMachine, recover_discrete_callable

ALPHABET = tuple(product((0, 1), repeat=2))


def reference(family, seed):
    rng = np.random.default_rng(seed)
    dimensions = (3, 3) if family == "coupled" else (5, 7)
    flags = tuple(int(rng.integers(n)) for n in dimensions)

    def transition(state, symbol):
        x, y = state
        a, b = symbol
        if family == "coupled":
            x, y = (x + y + (1 + a) * (1 + b)) % 3, (y + x + a) % 3
        else:
            x, y = (x + a + 1) % 5, (y + b + 1) % 7
        return (x, y), (int(x == flags[0]), int(y == flags[1]))

    return transition


def callable_for(transition, channel):
    state = (0, 0)

    def reset():
        nonlocal state
        state = (0, 0)

    def step(a, b):
        nonlocal state
        state, value = transition(state, (a, b))
        return value if channel is None else value[channel]

    return step, reset


def verify(run, transition, channel):
    model = StreamMachine.load(run)

    def oracle(state, symbol):
        after, value = transition(state, symbol)
        return after, value if channel is None else value[channel]

    verdict = model.verify((0, 0), oracle)
    factors = []
    if channel is None:
        factored = model.factor_outputs()
        for channels, machine in factored.factors:

            def projected(state, symbol, channels=channels):
                after, value = transition(state, symbol)
                return after, tuple(value[i] for i in channels)

            factors.append(
                {
                    "channels": channels,
                    "states": len(machine.transitions),
                    "verdict": machine.verify((0, 0), projected),
                }
            )
        for word in product(ALPHABET, repeat=3):
            assert model.predict(word) == factored.predict(word)
    queries = calls = 0
    with (run / "queries.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            state = (0, 0)
            outputs = []
            for symbol in row["input"]:
                state, value = oracle(state, symbol)
                outputs.append(value)
            assert json.loads(json.dumps(outputs)) == row["output"]
            queries += 1
            calls += len(outputs)
    stats = json.loads((run / "statistics.json").read_text())
    assert (queries, calls) == (stats["queries"], stats["symbols"])
    return {
        "states": len(model.transitions),
        "queries": queries,
        "calls": calls,
        "verdict": verdict,
        "factors": factors,
    }


def run_benchmark(out, audit_only):
    if not audit_only:
        out.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in range(4):
        for family in ("coupled", "independent"):
            transition = reference(family, seed)
            for method, channels in (("joint", (None,)), ("separate", (0, 1))):
                fits = []
                for channel in channels:
                    run = out / f"{family}-{seed}-{method}-{channel}"
                    if not audit_only:
                        step, reset = callable_for(transition, channel)
                        start = time.monotonic()
                        recover_discrete_callable(
                            step,
                            ALPHABET,
                            reset=reset,
                            output=run,
                            seed=seed,
                            max_queries=6000 // len(channels),
                            max_symbols=60000 // len(channels),
                            max_states=64,
                            checks=120 // len(channels),
                            check_length=16,
                        )
                        (run / "elapsed.json").write_text(
                            json.dumps(time.monotonic() - start)
                        )
                    stats = json.loads((run / "statistics.json").read_text())
                    fit = {
                        "reason": stats["reason"],
                        "calls": stats["symbols"],
                        "queries": stats["queries"],
                        "seconds": json.loads((run / "elapsed.json").read_text()),
                    }
                    if (run / "stream.json").exists():
                        fit.update(verify(run, transition, channel))
                    fits.append(fit)
                results.append(
                    {
                        "family": family,
                        "seed": seed,
                        "method": method,
                        "equivalent": all(
                            f.get("verdict", {}).get("status") == "equivalent"
                            for f in fits
                        ),
                        "calls": sum(f["calls"] for f in fits),
                        "fits": fits,
                    }
                )
    path = out / "results.json"
    if audit_only:
        assert json.loads(json.dumps(results)) == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    run_benchmark(args.out, args.audit_only)
