"""Compare first GPS-aiding decisions from separate native and fitted cold receivers."""

import argparse
import json
from pathlib import Path

import aiding_entry
import aiding_symbolic
import cold_receiver
import gps_alignment
import gps_arrivals
import numpy as np

from pysr.recursive.expressions import Node, evaluate


def inputs(rows, receiver, delays):
    x = np.zeros((len(rows), 13), dtype=np.uint32)
    x[:, [0, 3, 4]] = receiver[:, [25, 34, 17]]
    x[:, 5] = rows[:, 6]
    x[:, 11] = rows[:, 0]
    for column, delay in zip([1, 2, 9], delays):
        x[delay:, column] = 1
    # All non-GPS sources unavailable; flow last observed long ago.
    x[:, 12] = x[:, 11] - np.uint32(10000)
    return x


def experiment(args):
    native, _ = aiding_entry.oracle(args.source, args.inventory, args.out / "entry")
    gps, _, _ = gps_alignment.oracle(
        args.source, args.inventory, args.out / "gps", cold=True
    )
    model = json.loads((args.checkpoint / "model.json").read_text())
    symbolic = Node.unpack(
        json.loads((args.checkpoint / "search.json").read_text())["reports"][-1]["tree"]
    )
    geom = cold_receiver.frozen("053")
    search = Node.unpack(
        cold_receiver.frozen("052", "search-refined.json")["reports"][-1][
            "expanded_tree"
        ]
    )
    rng = np.random.default_rng(5504)
    records = []
    failures = control = tested = symbolic_errors = 0
    for i in range(32):
        start, rows = cold_receiver.episode(rng, i)
        delays = rng.integers(0, 55, size=3)
        truth = gps(rows, start)
        rx = np.array(
            list(
                gps_arrivals.predicted_packets(
                    rows,
                    start,
                    cold_receiver.frozen("052"),
                    search,
                    geom,
                    cold_receiver.Acquisition(cold_receiver.frozen("054"), geom),
                )
            )
        )
        ref = native(inputs(rows, truth, delays))[:, 4]
        x = aiding_entry.features(inputs(rows, rx, delays))
        z = np.column_stack([aiding_entry.predict(t, x) for t in model["helpers"]])
        got = aiding_entry.predict(model["entry"], aiding_entry.compose(x, z))
        z[:, 0] = evaluate(symbolic, aiding_symbolic.design(x), {}) > 0.5
        searched = aiding_entry.predict(model["entry"], aiding_entry.compose(x, z))

        def first(modes):
            found = np.flatnonzero(modes == 0)
            return int(found[0]) if len(found) else None

        j = first(ref)
        k = first(got)
        sj = first(searched)
        symbolic_errors += int(j != sj)
        premature = first(np.where(rx[:, 17], 0, 1))
        stop = min(
            j + 1 if j is not None else len(rows), k + 1 if k is not None else len(rows)
        )
        tested += stop
        failures += int(np.sum(got[:stop] != ref[:stop]))
        control += int(premature != j)
        records.append(
            {
                "episode": i,
                "native": j,
                "fitted": k,
                "first_recall": premature,
                "with_searched_gate": sj,
            }
        )
    result = {
        "seed": 5504,
        "compared_unaided_frames": tested,
        "mismatches": failures,
        "searched_gate_wrong_episodes": symbolic_errors,
        "recall_only_wrong_episodes": control,
        "first_entry_frames": records,
    }
    p = args.out / "results.json"
    if args.replay:
        if result != json.loads(p.read_text()):
            raise ValueError("replay differs")
    else:
        p.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "checkpoint", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    experiment(p.parse_args())
