"""Learn binary stream machines and evaluate their ordered-input extensions."""

import argparse
import ctypes as ct
import itertools
import json
from collections import deque
from pathlib import Path

import numpy as np
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.finite_stream import StreamMachine, fit_stream_machine


def compare_binary_reference(model, size, rank):
    """Check all reachable paired states of the fit and the source-derived machine.

    Reference state holds the number of stored bits, number of ones, and the
    native eviction phase. Store a shortest witness if the two machines differ.
    """
    initial = (0, 0, 0, True)
    queue = deque([(initial, ())])
    visited = {initial}
    edges = 0
    while queue:
        (state, count, ones, drop_high), prefix = queue.popleft()
        for bit in (0, 1):
            edges += 1
            n = min(size, count + 1)
            removed = int(count == size and (ones > 0 if drop_high else ones == size))
            total = ones - removed + bit
            index = n // 2 if n < size else rank
            expected = int(index >= n - total)
            dest, output = model.transitions[state][bit]
            if output != expected:
                return {
                    "agreement": False,
                    "witness": prefix + (bit,),
                    "expected": expected,
                    "predicted": output,
                }
            pair = (dest, n, total, not drop_high)
            if pair not in visited:
                visited.add(pair)
                queue.append((pair, prefix + (bit,)))
    return {"agreement": True, "reachable_pairs": len(visited), "checked_edges": edges}


def run(source, out):
    bind = compile_library(source, out, "Filter/ModeFilter.cpp", "order_probe.cpp")
    ptr = np.ctypeslib.ndpointer(np.int16, ndim=1, flags="C_CONTIGUOUS")
    results = []
    for size in (3, 5):
        native = bind(f"order{size}", None, ct.c_uint8, ptr, ct.c_size_t, ptr)
        for rank in range(size):

            def oracle(word, native=native, rank=rank):
                x = np.asarray(word, dtype=np.int16)
                y = np.empty_like(x)
                native(rank, x, len(x), y)
                return y.tolist()

            row = {"size": size, "rank": rank}
            with (out / f"queries-{size}-{rank}.jsonl").open("w") as stream:
                model = fit_stream_machine(
                    oracle,
                    (0, 1),
                    statistics=row,
                    log=lambda q: print(json.dumps(q), file=stream),
                )
            results.append(row)
            if model is None:
                continue
            model = StreamMachine.unpack(json.loads(json.dumps(model.pack())))
            row.update(states=len(model.transitions), model=model.pack())
            row["binary_reference"] = compare_binary_reference(model, size, rank)
            rng = np.random.default_rng(207)
            for label, words in (
                ("binary", itertools.product((0, 1), repeat=12)),
                ("ordered", itertools.product((-3, 1, 7), repeat=8)),
                ("int16_sample", rng.integers(-32768, 32768, (128, 48))),
            ):
                failures = count = 0
                for word in words:
                    expected = oracle(word)
                    actual = (
                        model.predict(word)
                        if label == "binary"
                        else model.predict_ordered(word)
                    )
                    failures += int(list(actual) != expected)
                    count += 1
                row[label] = {"episodes": count, "failures": failures}
            print(size, rank, row["states"], row["ordered"], flush=True)
    (out / "results.json").write_text(
        json.dumps({"source": SOURCE_REV, "results": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    run(args.source.resolve(), args.out.resolve())
