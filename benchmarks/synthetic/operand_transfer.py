"""Transfer a numerical vector model's operand to fresh real PySR searches."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from vector_history import generator

from pysr.recursive import RecursivePySRRegressor, VectorAffineHistoryRegressor
from pysr.recursive.callable import recover_callable
from pysr.recursive.expressions import render


def run(out, audit):
    if not audit:
        out.mkdir(parents=True, exist_ok=False)
        step, reset, _ = generator(0, "sum_phase")
        start = time.monotonic()
        recover_callable(
            step,
            [(-1, 1)] * 2,
            reset=reset,
            seed=0,
            output=out / "donor",
            training=20,
            selection=8,
            episode_length=16,
            estimator=VectorAffineHistoryRegressor(max_phase_expressions=256),
        )
        (out / "donor" / "elapsed.json").write_text(
            json.dumps(time.monotonic() - start)
        )
    donor = VectorAffineHistoryRegressor.load(out / "donor")
    hint = donor.phase_operand_
    records = []
    for seed in range(2):
        rng = np.random.default_rng(71300 + seed)
        x, v, test = (rng.uniform(-1, 1, (n, 4)) for n in (160, 80, 512))
        for family in ("product", "linear"):

            def target(rows, family=family):
                a, b, c, d = rows.T
                if family == "product":
                    return (a * a + b * b) * (c * c + d * d)
                return a - b

            for transfer in (False, True):
                path = out / f"{family}-{seed}-{transfer}"
                if not audit:
                    model = RecursivePySRRegressor(
                        base_operators={2: ["+", "-", "*"]},
                        rounds=2,
                        total_search_budget=12,
                        maxsize=19,
                        random_state=seed,
                        complexity_penalty=1e-5,
                    )
                    model.fit(
                        x,
                        target(x),
                        validation_data=(v, target(v)),
                        operator_hints=(hint,) if transfer and hint is not None else (),
                    )
                    model.save(path)
                model = RecursivePySRRegressor.load(path)
                names = {
                    k
                    for k, info in model.provenance_.items()
                    if info.get("source") == "operator_hint"
                }
                candidates = [
                    c
                    for e in model.discovery_history_
                    for c in e["candidates"]
                    if names.intersection(c["used"]) and not c["supplied_guess"]
                ]
                best = model.equations_[0]
                records.append(
                    {
                        "seed": seed,
                        "family": family,
                        "transfer": transfer,
                        "donor": render(hint) if hint is not None else None,
                        "equation": render(best["tree"]),
                        "expanded": model.export_model(expand_operators=True),
                        "transferred_calls_in_winner": sum(
                            n.kind == "learned" and n.value in names
                            for n in best["tree"].walk()
                        ),
                        "unsupplied_candidates_using_hint": len(candidates),
                        "example": candidates[0] if candidates else None,
                        "max_error": float(
                            np.max(np.abs(model.predict(test) - target(test)))
                        ),
                        "length": best["description_length"],
                        "expanded_size": best["expanded_size"],
                        "iterations": sum(
                            e["iterations"] for e in model.discovery_history_
                        ),
                        "evaluations": sum(
                            e["evaluations"] for e in model.discovery_history_
                        ),
                        "fit_seconds": model.elapsed_seconds_,
                        "donor_seconds": json.loads(
                            (out / "donor" / "elapsed.json").read_text()
                        )
                        if transfer
                        else 0.0,
                    }
                )
    path = out / "results.json"
    if audit:
        assert json.loads(path.read_text()) == records
    else:
        path.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    run(args.out, args.audit_only)
