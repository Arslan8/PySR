"""Evaluate joint affine updates from two-input, two-output numerical calls."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pysr.recursive import VectorAffineHistoryRegressor, challenge_callable
from pysr.recursive.callable import recover_callable


def generator(seed, family):
    rng = np.random.default_rng(4000 + seed)
    a = rng.uniform(-1, 1, (2, 2))
    a *= 0.75 / np.linalg.norm(a, 2)
    if family == "diagonal":
        a = np.diag(np.diag(a))
    b = rng.uniform(-1, 1, (2, 2))
    c = rng.uniform(-0.3, 0.3, 2)
    omega, phase = rng.uniform(1.5, 9.5), rng.uniform(-2.0, 2.0)
    other = rng.uniform(2.1, 11.8)
    last = np.zeros(2)

    def reset():
        last[:] = 0.0

    def step(u, v):
        last[:] = c + b @ [u, v] + a @ last
        if family == "nonlinear":
            last[0] += u * v
        elif family == "square":
            last[1] -= 0.7 * v * v
        elif family == "sinusoidal":
            last[0] += np.sin(3 * u)
        elif family == "phase_shifted":
            last[1] += 0.6 * np.cos(omega * v + phase)
        elif family == "two_channels":
            last[0] += np.sin(omega * u) + np.cos(omega * v + phase)
        elif family == "distinct_frequencies":
            last[1] += np.cos(other * u + phase) - 0.65 * np.sin(omega * v)
        elif family == "periodic_product":
            last[0] += np.sin(omega * u) * np.cos(other * v + phase)
        elif family == "mixed_periodic":
            first, second = np.sin(other * u + phase), np.cos(omega * v)
            last[1] += 0.4 * first - 0.35 * second + 0.8 * first * second
        elif family == "chirp":
            last[0] += np.cos(omega * u * u + phase)
        elif family == "cross_phase":
            last[1] += np.sin(other * u * v + phase) + 0.3 * u * v
        elif family == "sum_phase":
            last[0] += np.cos(omega * (u * u + v * v) + phase)
        elif family == "signed_phase":
            last[1] += np.sin(other * (u * v - v) + phase)
        elif family == "exponential_phase":
            last[0] += np.cos(omega * np.exp(u + v))
        return last

    return step, reset, (c, b, a)


def evaluate(
    out,
    audit_only,
    compare_products=False,
    compare_harmonics=False,
    compare_pairs=False,
    compare_interactions=False,
    compare_product_phases=False,
    compare_expression_phases=False,
):
    if not audit_only:
        out.mkdir(parents=True, exist_ok=False)
    rows = []
    families = ("coupled", "diagonal", "nonlinear")
    compare_product_phases = compare_product_phases or compare_expression_phases
    compare_interactions = compare_interactions or compare_product_phases
    compare_pairs = compare_pairs or compare_interactions
    if compare_expression_phases:
        families = (
            "coupled",
            "chirp",
            "sum_phase",
            "signed_phase",
            "exponential_phase",
        )
    elif compare_product_phases:
        families = ("coupled", "periodic_product", "chirp", "cross_phase", "sum_phase")
    elif compare_interactions:
        families = (
            "coupled",
            "distinct_frequencies",
            "periodic_product",
            "mixed_periodic",
            "chirp",
        )
    elif compare_pairs:
        families = (
            "coupled",
            "square",
            "phase_shifted",
            "two_channels",
            "distinct_frequencies",
            "periodic_product",
        )
    elif compare_products or compare_harmonics:
        families += ("square", "sinusoidal")
    if compare_harmonics:
        families += ("phase_shifted", "two_channels")
    for seed in range(4 if compare_interactions else 3):
        for family in families:
            for extended in (False, True):
                coupled = (
                    extended or compare_products or compare_harmonics or compare_pairs
                )
                product_trials = (
                    3
                    if compare_pairs
                    or compare_harmonics
                    or (compare_products and extended)
                    else 0
                )
                harmonic_trials = (
                    2 if compare_pairs or (compare_harmonics and extended) else 0
                )
                pair_trials = int(compare_interactions or (compare_pairs and extended))
                interaction_trials = int(
                    compare_product_phases or (compare_interactions and extended)
                )
                phase_trials = (
                    3
                    if compare_expression_phases
                    or (compare_product_phases and extended)
                    else 0
                )
                expression_trials = 256 if compare_expression_phases and extended else 0
                run = out / f"{family}-{seed}-{extended}"
                step, reset, (c, b, a) = generator(seed, family)
                if not audit_only:
                    start = time.monotonic()
                    recover_callable(
                        step,
                        [(-1, 1)] * 2,
                        reset=reset,
                        seed=seed,
                        output=run,
                        training=20,
                        selection=8,
                        episode_length=16,
                        estimator=VectorAffineHistoryRegressor(
                            coupled=coupled,
                            max_product_trials=product_trials,
                            max_harmonic_trials=harmonic_trials,
                            max_harmonic_pair_trials=pair_trials,
                            max_interaction_trials=interaction_trials,
                            max_product_phase_trials=phase_trials,
                            max_phase_expressions=expression_trials,
                        ),
                    )
                    (run / "elapsed.json").write_text(
                        json.dumps(time.monotonic() - start)
                    )
                frozen = VectorAffineHistoryRegressor.load(run)
                test_seed = (
                    95800
                    if compare_interactions
                    else (31800 if compare_pairs else 8000)
                )
                if compare_product_phases:
                    test_seed = 178900
                if compare_expression_phases:
                    test_seed = 227300
                rng = np.random.default_rng(test_seed + seed)
                errors = []
                for _ in range(12):
                    x = rng.uniform(-1, 1, (96, 2))
                    reset()
                    truth = np.stack([step(*pair).copy() for pair in x])
                    errors.append(frozen.predict(x) - truth)
                err = np.asarray(errors)
                winner = min(
                    (r for r in frozen.history_ if "score" in r),
                    key=lambda r: r["score"],
                )
                coef_error = None
                if (
                    family in ("coupled", "diagonal")
                    and frozen.product_ is None
                    and not frozen.harmonics_
                    and winner["feedback_lags"] == 1
                    and winner["input_lags"] == 0
                ):
                    coef_error = float(
                        max(
                            np.max(np.abs(frozen.intercept_ - c)),
                            np.max(np.abs(frozen.input_weights_[0].T - b)),
                            np.max(np.abs(frozen.feedback_weights_[0].T - a)),
                        )
                    )
                audit = {}
                if compare_pairs or compare_harmonics:
                    audit = {
                        **(
                            {"max_harmonic_pair_trials": pair_trials}
                            if compare_pairs
                            else {}
                        ),
                        **(
                            {"max_interaction_trials": interaction_trials}
                            if compare_interactions
                            else {}
                        ),
                        **(
                            {"max_product_phase_trials": phase_trials}
                            if compare_product_phases
                            else {}
                        ),
                        **(
                            {"max_phase_expressions": expression_trials}
                            if compare_expression_phases
                            else {}
                        ),
                        "max_harmonic_trials": harmonic_trials,
                        "max_product_trials": product_trials,
                        "challenge": challenge_callable(
                            step,
                            reset=reset,
                            predict=frozen.predict,
                            bounds=[(-1, 1)] * 2,
                            seed=(
                                224310
                                if compare_expression_phases
                                else 162810
                                if compare_product_phases
                                else 114900
                                if compare_interactions
                                else (73100 if compare_pairs else 213400)
                            )
                            + seed,
                            episodes=12,
                            length=64,
                            atol=1e-10,
                        ),
                    }
                rows.append(
                    {
                        **audit,
                        "seed": seed,
                        "family": family,
                        "coupled_search": coupled,
                        **(
                            {"max_product_trials": product_trials}
                            if compare_products
                            else {}
                        ),
                        "selected": winner,
                        "test_steps": 1152,
                        "max_error": float(np.max(np.abs(err))),
                        "mse": float(np.mean(err**2)),
                        "matrix_and_offset_max_error": coef_error,
                        "equation": frozen.format_model(),
                        "fit_seconds": json.loads((run / "elapsed.json").read_text()),
                    }
                )
                if extended:
                    assert (run / "queries.jsonl").read_bytes() == (
                        out / f"{family}-{seed}-False" / "queries.jsonl"
                    ).read_bytes()
    path = out / "results.json"
    if audit_only:
        assert rows == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--audit-only", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--compare-products", action="store_true")
    group.add_argument("--compare-harmonics", action="store_true")
    group.add_argument("--compare-pairs", action="store_true")
    group.add_argument("--compare-interactions", action="store_true")
    group.add_argument("--compare-product-phases", action="store_true")
    group.add_argument("--compare-expression-phases", action="store_true")
    args = p.parse_args()
    evaluate(
        args.out,
        args.audit_only,
        args.compare_products,
        args.compare_harmonics,
        args.compare_pairs,
        args.compare_interactions,
        args.compare_product_phases,
        args.compare_expression_phases,
    )
