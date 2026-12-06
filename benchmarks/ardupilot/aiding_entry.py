"""Learn the unaided entry decision from repeated native calls, including rival sources."""

import argparse
import ctypes as ct
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
from covariance_input import definition
from native import compile_library
from run import SOURCE_REV
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).parent
NAMES = [
    "readyToUseGPS",
    "readyToUseRangeBeacon",
    "readyToUseExtNav",
    "optFlowDataPresent",
]
PARENT = "NavEKF2_core::setAidingMode()"


def oracle(source, inventory, out):
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as stream:
        entries = {r["signature"]: r for r in map(json.loads, stream)}
    sigs = ["NavEKF2_core::" + name + "(void) const" for name in NAMES]
    members = [definition(source, entries[s]).decode() for s in sigs]
    parent = definition(source, entries[PARENT]).decode()
    section = parent[
        parent.index("case AID_NONE:") : parent.index("case AID_RELATIVE:")
    ]
    base = source / "libraries/AP_NavEKF2"
    header = (base / "AP_NavEKF2_core.h").read_text()
    start = header.index("enum AidingMode {")
    enum = header[start : header.index("};", start) + 2]
    (flow,) = [
        s
        for s in (base / "AP_NavEKF2.h").read_text().splitlines()
        if s.startswith("#define FLOW_USE_NAV ")
    ]
    out.mkdir(parents=True, exist_ok=True)
    wrapper = out.resolve() / "entry.cpp"
    wrapper.write_text(
        Path(__file__)
        .with_suffix(".cpp.in")
        .read_text()
        .replace("@ENTRY@", section)
        .replace("@MEMBERS@", "\n".join(members))
        .replace("@ENUM@", enum)
        .replace("@FLOW@", flow)
    )
    ptr = np.ctypeslib.ndpointer(dtype=np.uint32, ndim=2, flags="C_CONTIGUOUS")
    f = compile_library(source, out, [], wrapper)("observe", None, ptr, ptr, ct.c_uint)

    def run(rows):
        out = np.empty((len(rows), 5), np.uint32)
        f(rows, out, len(rows))
        return out

    return run, {s: entries[s]["body_hash"] for s in sigs + [PARENT]}


def features(rows):
    # Unsigned elapsed time is a supplied representation; the threshold is fitted.
    return np.column_stack((rows[:, :11], rows[:, 11] - rows[:, 12]))


def compose(x, y):
    return np.column_stack((y[:, :4], x[:, [1, 2, 9, 10]]))


def fit(x, y):
    estimator = DecisionTreeClassifier(random_state=55).fit(x, y)
    tree = estimator.tree_

    def export(i):
        if tree.children_left[i] == -1:
            return int(estimator.classes_[tree.value[i].argmax()])
        return [
            int(tree.feature[i]),
            float(tree.threshold[i]),
            export(tree.children_left[i]),
            export(tree.children_right[i]),
        ]

    return export(0)


def predict(tree, x):
    if isinstance(tree, int):
        return np.full(len(x), tree)
    index, cut, left, right = tree
    return np.where(x[:, index] <= cut, predict(left, x), predict(right, x))


def rows(seed, n):
    rng = np.random.default_rng(seed)
    x = rng.integers(2, size=(n, 13), dtype=np.uint32)
    x[:, 5] = rng.integers(4, size=n)
    x[:, 10] = rng.integers(3, size=n)
    x[:, 11] = rng.integers(2**32, size=n, dtype=np.uint32)
    x[:, 12] = x[:, 11] - rng.integers(512, size=n, dtype=np.uint32)
    return x


def challenge():
    combos = np.array(
        list(
            itertools.product(
                *[
                    range(4) if j == 5 else range(3) if j == 10 else range(2)
                    for j in range(11)
                ]
            )
        ),
        dtype=np.uint32,
    )
    for now, age in itertools.product(
        [0, 4294967295], [0, 1, 198, 199, 200, 201, 255, 4294967295]
    ):
        clocks = np.tile([now, (now - age) % 2**32], (len(combos), 1)).astype(np.uint32)
        yield np.column_stack((combos, clocks))


def main(args):
    run, hashes = oracle(args.source, args.inventory, args.out)
    path = args.out / "model.json"
    if not args.replay:
        r = rows(5501, 65536)
        x, y = features(r), run(r)
        helpers = [fit(x, y[:, j]) for j in range(4)]
        # Train the caller on predictions of the frozen callees on independent calls.
        r = rows(5502, 32768)
        x, y = features(r), run(r)
        z = np.column_stack([predict(t, x) for t in helpers])
        model = {
            "helpers": helpers,
            "entry": fit(compose(x, z), y[:, 4]),
            "flat": fit(x, y[:, 4]),
        }
        path.write_text(json.dumps(model, indent=2) + "\n")
    model = json.loads(path.read_text())
    errors = np.zeros(6, int)
    counts = np.zeros(3, int)
    control = total = 0
    first = None
    for r in challenge():
        x, y = features(r), run(r)
        z = np.column_stack([predict(t, x) for t in model["helpers"]])
        c = compose(x, z)
        decision = predict(model["entry"], c)
        got = np.column_stack((z, decision, predict(model["flat"], x)))
        err = got != y[:, [0, 1, 2, 3, 4, 4]]
        errors += err.sum(axis=0)
        if first is None and err.any():
            i = np.flatnonzero(err.any(axis=1))[0]
            first = {
                "input": r[i].tolist(),
                "reference": y[i].tolist(),
                "candidate": got[i].tolist(),
            }
        c[:, 0] = 0
        control += int((predict(model["entry"], c) != y[:, 4]).sum())
        counts += np.bincount(y[:, 4], minlength=3)
        total += len(r)
    report = {
        "revision": SOURCE_REV,
        "members": hashes,
        "cases": total,
        "mismatches": errors.tolist(),
        "first_difference": first,
        "native_absolute_none_relative": counts.tolist(),
        "gps_gate_removed_errors": control,
    }
    record = args.out / "results.json"
    if args.replay:
        assert report == json.loads(record.read_text())
    else:
        record.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if errors[:5].any():
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    main(p.parse_args())
