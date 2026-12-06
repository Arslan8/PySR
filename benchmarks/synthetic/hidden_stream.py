"""Learn rare responses from calls and exhaustively compare frozen stream behavior."""

import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import numpy as np

from pysr.recursive.finite_stream import StreamMachine, recover_discrete_callable


def make_target(pattern):
    memory = []

    def step(symbol):
        memory.append(symbol)
        output = int(tuple(memory) == pattern)
        if len(memory) == len(pattern):
            del memory[0]
        return output

    return step, memory.clear


def audit(pattern, model):
    # The reference source retains the last len(pattern)-1 symbols. Explore
    # its product with the restored transition table from their reset states.
    queue = deque([((), 0, ())])
    seen = {((), 0)}
    step, reset = make_target(pattern)
    edges = 0
    while queue:
        memory, state, prefix = queue.popleft()
        for i, symbol in enumerate(model.alphabet):
            reset()
            for old in memory:
                step(old)
            expected = step(symbol)
            dest, actual = model.transitions[state][i]
            edges += 1
            if actual != expected:
                return {
                    "equivalent": False,
                    "witness": prefix + (symbol,),
                    "expected": expected,
                    "predicted": actual,
                    "edges": edges,
                }
            next_memory = (
                (memory + (symbol,))[-(len(pattern) - 1) :] if len(pattern) > 1 else ()
            )
            pair = next_memory, dest
            if pair not in seen:
                seen.add(pair)
                queue.append((next_memory, dest, prefix + (symbol,)))
    return {"equivalent": True, "pairs": len(seen), "edges": edges}


def evaluate(out, length=6):
    if length < 1:
        raise ValueError("expected a positive private pattern length")
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in range(12):
        pattern = tuple(
            map(int, np.random.default_rng(1000 + seed).integers(3, size=length))
        )
        for strategy, checks, check_length, systematic in (
            ("random", 1100, 6, 0),
            ("long_random", 206, 32, 0),
            ("systematic", 0, 6, 1100),
            ("windows", 0, 32, 0),
        ):
            step, reset = make_target(pattern)
            run = out / f"{seed}-{strategy}"
            start = time.monotonic()
            model = recover_discrete_callable(
                step,
                (0, 1, 2),
                reset=reset,
                output=run,
                seed=seed,
                max_queries=3500,
                max_symbols=25000,
                max_states=32,
                check_length=check_length,
                checks=checks,
                systematic_checks=systematic,
                window_symbols=6600 if strategy == "windows" else 0,
            )
            elapsed = time.monotonic() - start
            stats = json.loads((run / "statistics.json").read_text())
            row = {
                "seed": seed,
                "strategy": strategy,
                "private_pattern": pattern,
                "fit_seconds": elapsed,
                **stats,
            }
            if model is not None:
                frozen = StreamMachine.load(run)
                row.update(states=len(frozen.transitions), audit=audit(pattern, frozen))
            results.append(row)
            (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


def verify_runs(out):
    """Recheck the transcripts, budget accounting, and exhaustive comparison after reload."""
    summaries = []
    for row in json.loads((out / "results.json").read_text()):
        run = out / f"{row['seed']}-{row['strategy']}"
        pattern = tuple(row["private_pattern"])
        step, reset = make_target(pattern)
        queries = symbols = 0
        with (run / "queries.jsonl").open() as stream:
            for line in stream:
                entry = json.loads(line)
                reset()
                assert entry["output"] == [step(s) for s in entry["input"]]
                queries += 1
                symbols += len(entry["input"])
        assert (queries, symbols) == (row["queries"], row["symbols"])
        options = json.loads((run / "manifest.json").read_text())["config"]
        assert queries <= options["max_queries"] and symbols <= options["max_symbols"]
        verdict = {}
        if "audit" in row:
            frozen = StreamMachine.load(run)
            verdict = audit(pattern, frozen)
            assert json.loads(json.dumps(verdict)) == row["audit"]
        summaries.append(
            {
                "seed": row["seed"],
                "strategy": row["strategy"],
                "private_pattern": "".join(map(str, pattern)),
                "queries": queries,
                "symbols": symbols,
                "fit_seconds": row["fit_seconds"],
                "states": row.get("states"),
                "reason": row["reason"],
                "equivalent": verdict.get("equivalent"),
                "edges": verdict.get("edges"),
                "witness": "".join(map(str, verdict.get("witness", ()))),
            }
        )
    with (out / "verified.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summaries[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--length", type=int, default=6)
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    if not args.audit_only:
        evaluate(args.output, args.length)
    verify_runs(args.output)
