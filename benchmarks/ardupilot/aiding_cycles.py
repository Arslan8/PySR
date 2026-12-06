"""Measure loss and reacquisition of navigation aiding in the complete EKF2 controller."""

import argparse
import json
from pathlib import Path

import aiding_entry
import aiding_reset
import aiding_symbolic
import cold_receiver
import gps_geometry
import numpy as np

from pysr.recursive.expressions import Node, evaluate

# Exposed clock slots: velocity, position, beacon, external position, flow, airspeed.
CLOCKS = np.array([8, 9, 10, 13, 24, 26])
MOD = 2**32


def sample(rng, i):
    r, g, s, p, d = aiding_reset.sample(rng, i)
    d = np.r_[d, 0.0, 0.0, r[12:14], rng.normal(size=3), np.zeros(3)]
    gate = np.zeros(20)
    gate[[9, 10, 13, 14, 15]] = [0.01, 1, 900, 300, 500]
    gate[17:19] = (int(r[0]) - 2000) % MOD
    return r, g, s, p, d, gate


def fit(run):
    r, g, s, p, d, h = sample(np.random.default_rng(5701), 0)
    r[:2] = [50000, 0]
    d[5:8] = 0

    def observe(ages):
        d[CLOCKS] = (r[0] - np.array(ages)) % MOD
        return run(r, g, s, p, d, h)[2]

    groups = [[], [], []]
    for i in range(6):

        def trial(age, i=i):
            a = np.full(6, age)
            a[i] = 0
            return observe(a)

        if trial(1200)[14] == 0:
            groups[0].append(i)
        if trial(700)[6] == 0:
            groups[1].append(i)
        elif trial(400)[6] == 0:
            groups[2].append(i)
    h[16] = 1
    h[17] = r[0]

    def cutoff(predicate):
        lo, hi = 0, 20000
        while lo < hi:
            m = (lo + hi) // 2
            if predicate(m):
                hi = m
            else:
                lo = m + 1
        return lo

    def stale_range(age):
        h[18] = r[0] - age
        return observe([700, 700, 700, 700, 0, 700])[14] == 0

    range_stale = cutoff(stale_range)
    r[1] = 2

    def lost_relative(age):
        d[24:26] = r[0] - age
        return run(r, g, s, p, d, h)[2][14] == 1

    return {
        "attitude": groups[0],
        "position": groups[1],
        "velocity": groups[2],
        "first_range_stale": range_stale,
        "first_relative_loss": cutoff(lost_relative),
    }


class Controller:
    def __init__(self, model):
        self.m = model
        self.reset = cold_receiver.frozen("056")
        self.geo = gps_geometry.predictor(cold_receiver.frozen("053"))
        self.tree = Node.unpack(cold_receiver.frozen("056", "search.json")[-1]["tree"])
        self.gps = Node.unpack(
            cold_receiver.frozen("055", "search.json")["reports"][-1]["tree"]
        )
        self.entry = cold_receiver.frozen("055")

    def step(self, r, g, s, p, d, h):
        r, s, p, d = r.copy(), s.copy(), p.copy(), d.copy()
        now = int(r[0])
        old = int(r[1])
        mode = old
        d[16] = old
        m = self.m
        age = lambda stamp: (now - stamp) % MOD
        x = h[:13].copy()
        x[11] = age(h[17])
        flow = aiding_entry.predict(self.entry["helpers"][3], x[None, :])[0]
        gps = evaluate(self.gps, aiding_symbolic.design(x[None, :]), {})[0] > 0.5
        if old == 1:
            if h[1] and h[2]:
                d[15] = aiding_reset.learned_bias(
                    self.reset, np.diag(p)[9:12], g[19:].reshape(3, 3), h[9], h[10]
                )
            x[9:11] = [d[15], h[16]]
            z = np.array([[gps, 0, 0, flow]])
            mode = int(
                aiding_entry.predict(
                    self.entry["entry"], aiding_entry.compose(x[None, :], z)
                )[0]
            )
        elif old == 2:
            if gps:
                mode = 0
            elif max(age(d[24]), age(d[25])) >= m["first_relative_loss"]:
                mode = 1
        else:
            times = age(d[CLOCKS])
            min_age = times[m["attitude"]].min()
            pos = times[m["position"]].min()
            vel = times[m["velocity"]].min()
            if min_age > h[13]:
                mode = 1
                d[[5, 6, 7, 17, 18]] = 1
            elif pos > (h[15] if vel <= min(h[13:16]) else h[14]):
                d[[5, 6, 7, 18]] = 1
                if h[16] == 1 and flow and age(h[18]) < m["first_range_stale"]:
                    mode = 1
        d[14] = mode
        if mode == old:
            return s, p, d
        if mode == 1:
            d[[5, 6]] = 1
            d[19:21] = s[0, 3:5]
            d[21] = h[19]
            d[22:24] = 0
            s[0, 5] = -h[19]
        elif mode == 2:
            d[[5, 6]] = 1
            d[24:26] = now
        else:
            d[[5, 6]] = 0
            d[[8, 9, 10, 13]] = now
        r[1] = mode
        r[12:14] = d[19:21]
        return aiding_reset.predicted(
            self.reset, self.geo, r, g, s, p, d, position_tree=self.tree, per_ms=True
        )


def isolated(run, model, seed):
    rng = np.random.default_rng(seed)
    worst = np.zeros(3)
    counts = np.zeros((3, 3), int)
    bad = 0
    first = None
    for i in range(8192):
        r, g, s, p, d, h = sample(rng, i)
        now = int(r[0])
        mode = i % 3
        h[:5] = rng.integers(2, size=5) if i % 4 else 1
        h[5] = rng.integers(4)
        h[16] = rng.integers(3)
        h[13:16] = rng.choice([199, 250, 499, 500, 800, 1000, 2000], 3)
        cut = int(rng.choice(h[13:16]))
        ages = rng.choice(
            [0, 199, 200, 499, 500, 5000, 5001, cut - 1, cut, cut + 1], 10
        )
        d[CLOCKS] = (now - ages[:6]) % MOD
        d[25] = (now - ages[6]) % MOD
        h[17:19] = (now - ages[7:9]) % MOD
        h[19] = rng.uniform(-25, 25)
        if i % 2:
            p[9:12, 9:12] *= 1e-15
        a = run(r, g, s, p, d, h)
        b = model.step(r, g, s, p, d, h)
        err = aiding_reset.error(a, b)
        worst = np.maximum(err, worst)
        counts[mode, int(a[2][14])] += 1
        if not np.all(err <= 1e-9):
            bad += 1
            if first is None:
                first = {
                    "case": i,
                    "r": r.tolist(),
                    "gate": h.tolist(),
                    "before": d.tolist(),
                    "native": a[2].tolist(),
                    "fitted": b[2].tolist(),
                    "errors": err.tolist(),
                }
    return {
        "cases": 8192,
        "seed": seed,
        "failures": bad,
        "first": first,
        "max_errors": worst.tolist(),
        "transition_counts": counts.tolist(),
    }


def cycles(run, model):
    rng = np.random.default_rng(5703)
    counts = np.zeros((3, 3), int)
    bad = wrong = 0
    first = None
    example = []
    reacquired = 0
    for ep in range(32):
        r, g, s, p, d, h = sample(rng, ep)
        p[9:12, 9:12] *= 1e-16
        d[14] = 1
        now = MOD - 1900 if ep % 2 == 0 else 315000
        d[CLOCKS] = (now - 20000) % MOD
        states = [(s.copy(), p.copy(), d.copy()) for _ in range(2)]
        h[:3] = 1
        h[5] = 0
        h[13:16] = rng.integers(500, 1800, 3)
        sequence = []
        for j in range(128):
            now = (now + int(rng.integers(90, 140))) % MOD
            phase = j % 64
            fix = phase < 12 or phase >= 50
            flow = 20 <= phase < 35
            h[3:5] = fix
            h[16] = int(flow)
            h[17:19] = now if flow else (now - 5000) % MOD
            h[19] = rng.uniform(-20, 40)
            r[0] = now
            r[2] = now if fix else (now - 2000) % MOD
            r[3:6] = (now - 2000) % MOD
            r[6:8] = [(now - 40) % MOD, (now - 75) % MOD]
            g[4:7] = rng.uniform(-3, 3, 3)
            r[28:30] = rng.uniform(-100, 100, 2)
            for a, step in enumerate((run, model.step)):
                s, p, d = states[a]
                r[1] = d[14]
                # Accepted observation events originate outside the controller.
                if fix and d[14] == 0:
                    d[[8, 9]] = now
                if flow and d[14] == 2:
                    d[24:26] = now
                if fix:
                    d[18] = 0
                states[a] = step(r, g, s, p, d, h)
            ref, got = states
            err = aiding_reset.error(ref, got)
            if not np.all(err <= 1e-9):
                bad += 1
                if first is None:
                    first = {
                        "episode": ep,
                        "frame": j,
                        "errors": err.tolist(),
                        "native": ref[2].tolist(),
                        "fitted": got[2].tolist(),
                    }
            old, new = map(int, ref[2][[16, 14]])
            counts[old, new] += 1
            wrong += int((0 if fix else 1) != new)
            if old != new:
                sequence.append(new)
                if ep == 0:
                    example.append([j, now, old, new])
        reacquired += sequence.count(0) >= 2
    return {
        "frames": 4096,
        "episodes": 32,
        "seed": 5703,
        "failures": bad,
        "first": first,
        "transition_counts": counts.tolist(),
        "reacquired_episodes": reacquired,
        "fix_only_control_errors": wrong,
        "example_transitions": example,
    }


def experiment(args):
    run, _, hashes = aiding_reset.oracle(args.source, args.inventory, args.out)
    path = args.out / "model.json"
    if not args.replay:
        path.write_text(json.dumps(fit(run), indent=2) + "\n")
    model = Controller(json.loads(path.read_text()))
    report = {
        "controller_hash": hashes["NavEKF2_core::setAidingMode()"],
        "regression": isolated(run, model, 5702),
        "isolated": isolated(run, model, 5704),
        "cycles": cycles(run, model),
    }
    path = args.out / "results.json"
    if args.replay:
        if report != json.loads(path.read_text()):
            raise ValueError("replay differs")
    else:
        path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if (
        report["regression"]["failures"]
        or report["isolated"]["failures"]
        or report["cycles"]["failures"]
        or report["cycles"]["reacquired_episodes"] != 32
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    experiment(p.parse_args())
