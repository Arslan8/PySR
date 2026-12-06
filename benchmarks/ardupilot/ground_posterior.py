"""Check the complete native selector's posterior call against the learned router and gain."""

import argparse
import json
from pathlib import Path

import numpy as np
import position_selector
from cold_receiver import frozen
from height_member import build_member
from mixed_fusion import MixedCorrection

from pysr.recursive.expressions import Node


def oracle(source, inventory, out):
    text, digest = position_selector.source_adapter(source, inventory)
    bind, _ = build_member(
        source,
        inventory,
        out,
        "\n#define NavEKF2_core Selector\n"
        + text
        + "\n#undef NavEKF2_core\n"
        + Path(__file__).with_suffix(".cpp.in").read_text(),
    )
    a = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    step = bind("combined", None, a, a, a, a, a, a)

    def run(r, v, noise, x, p):
        x, p = x.copy(), p.copy()
        diagnostics = np.zeros(18)
        step(r, v, noise, x, p, diagnostics)
        return x, p, diagnostics

    return run, digest


def assess(args):
    run, digest = oracle(args.source, args.inventory, args.out / "native")
    model = MixedCorrection()
    wiring = frozen("044", "wiring.json")
    route = position_selector.with_hold_expression(
        frozen("061", "selector.json")["model"],
        Node.unpack(frozen("061", "hold.json")["reports"][-1]["tree"]),
    )
    rng = np.random.default_rng(6117)
    worst = np.zeros(3)
    bad = skipped = 0
    first = None
    for ep in range(64):
        x = rng.normal(size=28)
        x[24:] /= np.linalg.norm(x[24:])
        a = rng.normal(size=(24, 24))
        p = a @ a.T / 24
        scale = np.sqrt(
            0.2 * np.asarray(model.caps) / np.maximum(p.diagonal(), 1e-8)
        ).clip(max=0.2)
        p *= np.outer(scale, scale)
        nx, fx = x, x
        np_, fp = p, p
        prior = np.zeros(6)
        delay = 0
        for j in range(32):
            r = np.r_[
                rng.integers(2, size=4),
                delay,
                rng.choice([0.002, 0.005, 0.01]),
                rng.integers(3),
            ].astype(float)
            v = np.r_[prior, rng.normal(size=8)]
            noise = np.r_[rng.uniform(0.5, 2, 4), rng.uniform(0, 2), 0.01, rng.normal()]
            nx, np_, expected = run(r, v, noise, nx, np_)
            output = position_selector.predict(r, v, route)
            flags = int(output[0])
            delay = int(output[1])
            prior = output[2:8]
            d = np.zeros(28)
            before_down = fx[8]
            if flags:
                mode = flags | (512 if r[0] else 0) | (8 if r[6] == 0 else 128)
                fx, fp, d = model.predict(fx, fp, prior, noise[:6], mode, wiring)
            else:
                skipped += 1
            filt = noise[6]
            if d[17]:
                dt = float(np.float32(0.001))
                # The low-pass state uses the innovation before sequential horizontal updates.
                filt = (
                    filt + (before_down - prior[5] - filt) * dt / (2 + dt)
                    if r[0]
                    else 0
                )
            got = np.r_[
                output[:8],
                filt,
                1001 if d[17] else 1000,
                1001 * d[16],
                1001 * d[15],
                d[13],
                d[14],
                d[12],
                output[8:],
            ]
            err = np.array(
                [abs(nx - fx).max(), abs(np_ - fp).max(), abs(expected - got).max()]
            )
            worst = np.maximum(worst, err)
            if not np.all(err <= 1e-9):
                bad += 1
                if first is None:
                    first = {
                        "episode": ep,
                        "frame": j,
                        "errors": err.tolist(),
                        "native": expected.tolist(),
                        "fitted": got.tolist(),
                    }
    result = {
        "body_hash": digest,
        "seed": 6117,
        "frames": 2048,
        "skipped": skipped,
        "failures": bad,
        "max_errors": worst.tolist(),
        "first": first,
    }
    path = args.out / "results.json"
    if args.replay:
        if result != json.loads(path.read_text()):
            raise ValueError("replay differs")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "inventory", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--replay", action="store_true")
    assess(p.parse_args())
