"""Source-assisted decomposition with parameters learned from native interventions."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from origin_height_input import native_probe

from pysr.recursive.rational import RationalMap, fit_rational

MASK = (1 << 32) - 1
LIMIT = 1600
ATOL = 1e-8


def fit(observe):
    probe = np.zeros(6)
    modes = {}
    for mode in range(5):
        # A positive elapsed time distinguishes a timestamp write from a no-op.
        writes = bool(observe(probe, False, 1, mode=mode)[2] == 124)
        if not writes:
            modes[mode] = None
            continue
        # At zero prior variance these outputs isolate process noise.
        rates = []
        for dt in range(LIMIT + 1):
            offset = observe(probe, False, dt, mode=mode)[1]
            unit = observe(probe, False, dt, mode=mode, velocity=(1, 0))[1]
            rates.append([offset, unit - offset])
        modes[mode] = rates
    rng = np.random.default_rng(3900)

    def correction(n):
        x = rng.uniform([0.1, 0.5, 1, -1, -1, -8], [4, 2, 4, 1, 1, 8], (n, 6))
        y = np.stack([observe(row, True, 0)[:2] - row[[5, 0]] for row in x])
        return x, y

    x, y = correction(512)
    v, t = correction(128)
    correction_models = [
        asdict(fit_rational(x, y[:, k], validation_data=(v, t[:, k]))) for k in range(2)
    ]
    # At zero elapsed time a change in variance exposes acceptance even if
    # the state residual vanishes. Find both edges by varying the GPS height.
    regressors = []
    centers = []
    radii = []
    for row in rng.uniform([0.1, 0.5, 1, -2, 0, -8], [4, 2, 4, 2, 1, 8], (64, 6)):
        edges = []
        for sign in (-1, 1):
            lo, hi = 0.0, 64.0
            for _ in range(50):
                mid = (lo + hi) / 2
                row[4] = sign * mid
                if observe(row, True, 0)[1] < row[0]:
                    lo = mid
                else:
                    hi = mid
            edges.append(sign * (lo + hi) / 2)
        regressors.append([1, row[3], row[0], row[1] ** 2, row[2]])
        centers.append(np.mean(edges))
        radii.append(((edges[1] - edges[0]) / 2) ** 2)

    def coefficients(values):
        raw = np.linalg.lstsq(regressors, values, rcond=None)[0]
        integers = np.rint(raw)
        if np.max(np.abs(regressors @ integers - values)) <= 1e-10:
            return integers.tolist()
        return raw.tolist()

    return {
        "modes": modes,
        "corrections": correction_models,
        "center": coefficients(centers),
        "radius_squared": coefficients(radii),
    }


def predictor(model):
    corrections = [RationalMap(**m) for m in model["corrections"]]

    def predict(x, good, dt, mode, previous, velocity):
        rates = model["modes"][str(mode)]
        if rates is None:
            return np.array([x[5], x[0], previous]), False
        fixed, scale = rates[min(dt, LIMIT)]
        row = x.copy()
        row[0] += fixed + scale * np.dot(velocity, velocity)
        features = np.array([1, row[3], row[0], row[1] ** 2, row[2]])
        radius = model["radius_squared"]
        residual = row[4] - features @ model["center"]
        # Use the source's division and association when fitted coefficients
        # permit a common factor. Multiplying out changes some boundary cases.
        if (
            radius[0:2] == [0, 0]
            and radius[2] == radius[3] == radius[4]
            and radius[2] > 0
        ):
            squared = residual * residual
            take = bool(
                good and squared / (row[0] + (features[3] + row[2])) < radius[2]
            )
        else:
            take = bool(good and residual * residual < features @ radius)
        out = row[[5, 0]].copy()
        if take:
            out += [m(row[None, :])[0] for m in corrections]
        return np.r_[out, (previous + dt) & MASK], take

    return predict


def run(source, inventory, out, frozen=None):
    raw, member, helper = native_probe(source, inventory, out)
    calls = 0

    def observe(*args, **kwargs):
        nonlocal calls
        calls += 1
        return raw(*args, **kwargs)

    path = out / "model.json"
    if frozen is None:
        path.write_text(json.dumps(fit(observe), allow_nan=False) + "\n")
    else:
        path = frozen
    training_calls = calls
    predict = predictor(json.loads(path.read_text()))
    rng = np.random.default_rng(13901)

    def sample():
        row = rng.uniform([0.1, 0.5, 1, -12, -12, -16], [4, 2, 4, 12, 12, 16])
        return (
            row,
            bool(rng.integers(2)),
            int(rng.integers(0, 5001)),
            int(rng.integers(5)),
            rng.uniform(-6, 6, 2),
        )

    def outcome(row, good, dt, mode, prev, vel):
        native = observe(row, good, dt, mode=mode, previous=prev, velocity=vel)
        # Compare with a denied measurement using exactly the same prior.
        denied = observe(row, False, dt, mode=mode, previous=prev, velocity=vel)
        return native, bool(native[1] < denied[1])

    def record(data, expected, actual, decision, guess, witness):
        errors = np.abs(expected[:2] - actual[:2])
        data["steps"] += 1
        data["accepted"] += int(decision)
        data["max_error"] = np.maximum(data["max_error"], errors).tolist()
        data["timestamp_mismatches"] += int(expected[2] != actual[2])
        data["decision_mismatches"] += int(decision != guess)
        if not (
            np.all(errors <= ATOL) and expected[2] == actual[2] and decision == guess
        ):
            data["failed_steps"] += 1
            if data["first_failure"] is None:
                data["first_failure"] = {
                    **witness,
                    "expected": expected.tolist(),
                    "actual": actual.tolist(),
                    "accepted": [decision, guess],
                }

    def stats():
        return {
            "steps": 0,
            "accepted": 0,
            "max_error": [0, 0],
            "timestamp_mismatches": 0,
            "decision_mismatches": 0,
            "failed_steps": 0,
            "first_failure": None,
        }

    independent, rollout, edge = stats(), stats(), stats()
    repeats = 0
    for i in range(4096):
        x, good, dt, mode, vel = sample()
        prev = MASK - 40 if i % 2 else int(rng.integers(2**32))
        expected, take = outcome(x, good, dt, mode, prev, vel)
        actual, guess = predict(x, good, dt, mode, prev, vel)
        if i < 64:
            repeats += int(
                not np.array_equal(
                    expected,
                    observe(x, good, dt, mode=mode, previous=prev, velocity=vel),
                )
            )
        record(independent, expected, actual, take, guess, {"index": i, "seed": 13901})
    for episode in range(32):
        actual = expected = np.array(
            [rng.uniform(-12, 12), rng.uniform(0.1, 4), MASK - 40]
        )
        now = int(expected[2])
        for step in range(128):
            x, good, dt, mode, vel = sample()
            now = (now + dt) & MASK
            x[[5, 0]] = actual[:2]
            prev = int(actual[2])
            actual, guess = predict(x, good, (now - prev) & MASK, mode, prev, vel)
            x[[5, 0]] = expected[:2]
            prev = int(expected[2])
            expected, take = outcome(x, good, (now - prev) & MASK, mode, prev, vel)
            record(
                rollout,
                expected,
                actual,
                take,
                guess,
                {"episode": episode, "step": step, "seed": 13901},
            )
    # Exactly representable gate boundary on unit total variance, independently
    # chosen from the source to challenge strict comparison and floating point.
    for total in (0.25, 1.0, 4.0, 16.0, 64.0):
        for sign in (-1, 1):
            boundary = 5.0 * np.sqrt(total)
            for magnitude in (
                np.nextafter(boundary, 0.0),
                boundary,
                np.nextafter(boundary, np.inf),
            ):
                x = np.array(
                    [
                        total / 2,
                        np.sqrt(total) / 2,
                        total / 4,
                        0.0,
                        sign * magnitude,
                        1.0,
                    ]
                )
                expected, take = outcome(x, True, 0, 0, 10, (0, 0))
                actual, guess = predict(x, True, 0, 0, 10, (0, 0))
                record(edge, expected, actual, take, guess, {"inputs": x.tolist()})
    report = {
        "member": member,
        "helper": helper,
        "training_calls": training_calls,
        "audit_calls": calls - training_calls,
        "tolerance": ATOL,
        "independent": independent,
        "rollout": rollout,
        "boundary": edge,
        "nondeterministic_repeats": repeats,
    }
    (out / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "inventory", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--frozen",
        type=Path,
        help="Replay this model without fitting in a fresh output directory",
    )
    a = p.parse_args()
    run(a.source, a.inventory, a.out, a.frozen)
