"""Compare the complete GPS reader from its first message, before an origin exists."""

import argparse
import json
from pathlib import Path

import gps_alignment
import gps_arrivals
import gps_mixed
import numpy as np
from run import SOURCE_REV

from pysr.recursive.expressions import Node
from pysr.recursive.expressions import evaluate as evaluate_tree
from pysr.recursive.harmonic import HarmonicModel

HERE = Path(__file__).parent


def frozen(index, filename="model.json"):
    return json.loads((HERE / "checkpoints" / index / filename).read_text())


class Acquisition:
    def __init__(self, model, geometry, *, ignore_wait=False, harmonic=None):
        self.lane = gps_alignment.Lane()
        self.common = None
        self.model = model
        self.geometry = geometry
        self.ignore_wait = ignore_wait
        self.height = Node.unpack(frozen("054", "search.json")["reports"][-1]["tree"])
        self.harmonic = (
            harmonic
            if harmonic is not None
            else HarmonicModel.unpack(frozen("015", "results.json")["model"])
        )

    def external(self, r):
        if r[37] and self.common is None:
            self.common = np.array([r[23], r[24], r[38]])

    def accept(self, r, speed, vertical, delayed):
        # These are actual outputs of the candidate receiver's accuracy filters
        # and queue, fed back independently of the reference trajectory.
        a = np.zeros(34)
        a[2:18] = [
            *r[:2],
            *r[23:25],
            r[5],
            r[9],
            r[28],
            r[12],
            r[13],
            r[14],
            r[15],
            speed,
            r[8],
            float(np.float32(r[27])),
            *delayed[2:4],
        ]
        a[18:27] = [*r[29:37], vertical]
        was_valid = self.lane.valid
        external = self.common
        self.common = self.lane.acquire(
            a, self.model, self.geometry, self.harmonic, self.common, self.ignore_wait
        )

        if self.lane.valid and not was_valid:
            scale = self.model["metres_per_cm"]
            shared_alt = external[2] * scale if external is not None else 0.0
            features = [[r[5] * scale, shared_alt, r[35], r[36], external is not None]]
            self.lane.ref = evaluate_tree(self.height, np.asarray(features), {})[0]

    def outputs(self):
        c = self.lane
        return [
            c.valid,
            *c.origin,
            c.ref,
            c.var,
            *c.earth,
            c.good,
            c.failed,
            c.passed,
            not c.valid,
        ]


def extend(rows):
    r = np.pad(rows, ((0, 0), (0, 11)))
    r[:, 21:23] = 0  # No preassigned geographic origin.
    r[:, 28:32] = [100, 255, 100, 1 + 8 + 32]
    return r


def prepare_navigation(data, index, rng):
    _, warm, raw, antenna, accel = data
    n = [39, 108, 56, 44][index % 4]
    warm = extend(np.repeat(warm[:1], n, axis=0))
    first = int(raw[0, 0])
    warm[:, 0:3] = ((first - np.arange(n, 0, -1) * 250) % gps_arrivals.MOD)[:, None]
    raw = extend(raw)
    raw[:, 9] = 8
    # Displace the first two fixes to challenge early latching.
    warm[:2, 23] += 300
    base = int(rng.integers(-15000, 120000))
    warm[:, 5] += base
    raw[:, 5] += base
    warm[:2, 5] += 200
    if index % 4 == 0:
        warm[:, 29] = raw[:, 29] = 1
        raw[:, 3] = 3
        raw[:, 6] = 0
    elif index % 4 == 2:
        warm[8, 37:39] = [1, warm[8, 5] - 180]
    elif index % 4 == 3:
        warm[:, 31] = 2 + 4
        warm[:, 35:37] = rng.uniform(-2, 2, (n, 2))
    return (int(warm[0, 0]) - 250) % gps_arrivals.MOD, warm, raw, antenna, accel


def episode(rng, i):
    n = 256
    start = gps_arrivals.MOD - 8000 if i % 2 else 5000
    times = (start + np.cumsum(rng.integers(100, 500, n))) % gps_arrivals.MOD
    _, warm, raw, _, _ = gps_mixed.episode(rng, times)
    r = extend(raw)
    r[:, 1] = (times - rng.integers(15, 240, n)) % gps_arrivals.MOD
    r[:, 2] = times
    r[:80, 3] = 3
    r[:80, 6] = 0
    r[:80, 9] = 8
    r[:80, 11] = 0.3
    r[:80, 13] = 0.6
    r[:80, 15] = 0.9
    r[:80, 23:25] = warm[0, 23:25]
    r[:80, 25:28] = 0
    r[80:, 28] = rng.integers(50, 350, n - 80)
    r[80:, 29] = rng.integers(0, 256, n - 80)
    r[80:, 30] = rng.integers(50, 200, n - 80)
    r[80:, 31] = rng.integers(0, 64, n - 80)
    r[80:, 32:35] = rng.uniform(0, 1.5, (n - 80, 3))
    r[:, 35:37] = rng.uniform(-3, 3, (n, 2))
    if i % 4 == 0:
        r[4, 37:39] = [1, 2200]
    elif i % 4 == 1:
        r[:80, 31] = 2 + 8 + 32
    elif i % 4 == 2:
        r[20:80, 31] = 2 + 4
    return start, r


def evaluate(reader, m):
    geom = frozen("053")
    search = Node.unpack(
        frozen("052", "search-refined.json")["reports"][-1]["expanded_tree"]
    )
    rxmodel = frozen("052")
    rng = np.random.default_rng(5402)
    worst = np.zeros(38)
    bad = withheld = ready = latched = 0
    first = example = None
    for i in range(32):
        start, rows = episode(rng, i)
        ref = reader(rows, start)
        got = np.array(
            list(
                gps_arrivals.predicted_packets(
                    rows, start, rxmodel, search, geom, Acquisition(m, geom)
                )
            )
        )
        err = np.abs(ref - got)
        exact = [*gps_arrivals.EXACT, 25, 26, 27, 28, 34, 35, 36, 37]
        failures = np.flatnonzero(
            np.any(err > 1e-9, axis=1) | np.any(ref[:, exact] != got[:, exact], axis=1)
        )
        bad += len(failures)
        worst = np.maximum(worst, err.max(axis=0))
        withheld += int(np.sum(ref[:, 25] == 0))
        ready += int(ref[:, 17].sum())
        acquired = np.flatnonzero(ref[:, 25])
        latched += int(len(acquired) > 0)
        if example is None and i % 4 == 1 and len(acquired):
            j = int(acquired[0])
            example = {
                "episode": i,
                "frame": j,
                "input_fix": rows[j, [23, 24, 5]].tolist(),
                "native": ref[j, 25:].tolist(),
                "fitted": got[j, 25:].tolist(),
            }
        if len(failures) and first is None:
            j = int(failures[0])
            first = {
                "episode": i,
                "frame": j,
                "columns": np.flatnonzero(err[j] > 1e-9).tolist(),
                "native": ref[j].tolist(),
                "fitted": got[j].tolist(),
            }
    return {
        "seed": 5402,
        "frames": 8192,
        "failed_frames": bad,
        "uninitialized_frames": withheld,
        "successful_recalls": ready,
        "initialized_episodes": latched,
        "max_errors": worst.tolist(),
        "first_failure": first,
        "example": example,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    reader, _, digest = gps_alignment.oracle(
        args.source, args.inventory, args.out, cold=True
    )
    result = {
        "revision": SOURCE_REV,
        "gps_sha256": digest,
        **evaluate(reader, frozen("054")),
    }
    path = args.out / "results.json"
    if args.replay:
        if result != json.loads(path.read_text()):
            raise ValueError("replay differs")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    if result["failed_frames"]:
        raise SystemExit(1)
