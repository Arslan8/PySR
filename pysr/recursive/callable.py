"""Recover a numerical model by running a callable within a caller-specified domain."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .driver import RecursivePySRRegressor
from .history import FeedbackHistoryModel, fit_feedback_history, fit_input_history
from .symbolic_history import RecursiveHistoryPySRRegressor
from .vector_history import VectorAffineHistoryRegressor


def _boundary_probe(row, bounds, index, rng):
    """Modify a scheduled call in place and record the applied intervention."""
    if index % 8 == 0:
        k = int(rng.integers(len(row)))
        if bounds[k, 0] <= 0 <= bounds[k, 1]:
            row[k] = 0
            return ["zero", k]
    elif index % 8 == 1 and len(row) > 1:
        a, b = map(int, rng.choice(len(row), 2, replace=False))
        lo, hi = max(bounds[a, 0], bounds[b, 0]), min(bounds[a, 1], bounds[b, 1])
        if lo <= hi:
            row[a] = row[b] = rng.uniform(lo, hi)
            return ["tie", a, b]
    return None


def recover_callable(
    function,
    bounds,
    *,
    source=None,
    reset=None,
    output,
    seed=0,
    training=192,
    selection=96,
    episode_length=32,
    max_order=12,
    estimator=None,
    feedback=None,
    boundary_probes=False,
):
    """Probe a scalar callable. With reset, counts denote episodes of episode_length.

    Stateless targets receive one positional argument per bound. The resettable
    input-history backend accepts one scalar argument per bound. Source may be a Path
    for native functions. A new run directory retains its queries and model.
    """
    if type(boundary_probes) is not bool:
        raise ValueError("boundary_probes must be boolean")
    symbolic_history = isinstance(estimator, RecursiveHistoryPySRRegressor)
    feedback_lags = estimator.config["feedback_lags"] if symbolic_history else None
    vector_history = isinstance(estimator, VectorAffineHistoryRegressor)
    if vector_history:
        feedback_lags = estimator.config["max_feedback_lags"]
    if feedback is None:
        feedback = (
            feedback_lags > 0
            if symbolic_history or vector_history
            else reset is not None
        )
    bounds = np.asarray(bounds, dtype=float)
    if (
        bounds.ndim != 2
        or bounds.shape[1] != 2
        or not len(bounds)
        or not np.isfinite(bounds).all()
        or np.any(bounds[:, 0] >= bounds[:, 1])
    ):
        raise ValueError("expected finite (lower, upper) bounds for each argument")
    if any(type(n) != int or n < 1 for n in (training, selection, episode_length)):
        raise ValueError("query counts must be positive integers")
    if (symbolic_history or vector_history) and (
        reset is None or feedback != (feedback_lags > 0)
    ):
        raise ValueError(
            "history estimator requires reset and consistent feedback settings"
        )
    if (
        reset is not None
        and estimator is not None
        and not (symbolic_history or vector_history)
    ):
        raise ValueError("resettable recovery uses the input-history backend")
    if feedback and reset is None:
        raise ValueError("feedback requires a resettable callable")
    # Explicit source is provenance only. Builtins and opaque native callables
    # can be probed through the same entry point without inspectable Python code.
    digest = (
        hashlib.sha256(Path(source).read_bytes()).hexdigest()
        if source is not None
        else None
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    probe_rng = (
        np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        if boundary_probes
        else None
    )
    manifest = {
        "function": getattr(
            function,
            "__qualname__",
            getattr(function, "__name__", type(function).__name__),
        ),
        "source_sha256": digest,
        "bounds": bounds.tolist(),
        "stateful": reset is not None,
        "training": training,
        "selection": selection,
        "episode_length": episode_length if reset is not None else None,
        "seed": seed,
        "boundary_probes": boundary_probes,
        "feedback": feedback,
        "max_order": max_order
        if reset is not None and not (symbolic_history or vector_history)
        else None,
        "symbolic_feedback_lags": feedback_lags if symbolic_history else None,
        "vector_history_config": estimator.config if vector_history else None,
        "symbolic_input_lags": estimator.config["input_lags"]
        if symbolic_history
        else None,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (output / "queries.jsonl").open("w", buffering=1) as stream:
        output_width = None

        def acquire(split, count):
            nonlocal output_width
            episodes = []
            query_index = 0
            for i in range(count):
                x = rng.uniform(
                    bounds[:, 0],
                    bounds[:, 1],
                    size=(episode_length if reset is not None else 1, len(bounds)),
                )
                if reset is not None:
                    reset()
                    print(
                        json.dumps({"phase": split, "episode": i, "event": "reset"}),
                        file=stream,
                    )
                y = []
                for j, row in enumerate(x):
                    probe = (
                        _boundary_probe(row, bounds, query_index, probe_rng)
                        if boundary_probes
                        else None
                    )
                    query_index += 1
                    entry = {
                        "phase": split,
                        "episode": i,
                        "step": j,
                        "args": row.tolist(),
                    }
                    if probe is not None:
                        entry["probe"] = probe
                    try:
                        raw = function(*row)
                        if vector_history:
                            vector = np.asarray(raw, dtype=float)
                            if vector.ndim != 1 or not len(vector):
                                raise ValueError("expected a nonempty output vector")
                            if output_width is not None and len(vector) != output_width:
                                raise ValueError("callable output width changed")
                            output_width = len(vector)
                            value = vector.tolist()
                        else:
                            value = float(raw)
                        if not np.isfinite(value).all():
                            raise ValueError("call returned a nonfinite output")
                    except Exception as exc:
                        print(json.dumps({**entry, "error": repr(exc)}), file=stream)
                        raise
                    print(json.dumps({**entry, "return": value}), file=stream)
                    y.append(value)
                episodes.append((x, np.asarray(y)))
            if reset is None:
                return np.vstack([x for x, y in episodes]), np.concatenate(
                    [y for x, y in episodes]
                )
            return episodes

        train = acquire("training", training)
        valid = acquire("selection", selection)
    if reset is None:
        model = RecursivePySRRegressor() if estimator is None else estimator
        model.fit(*train, validation_data=valid)
        model.save(output)
    elif symbolic_history or vector_history:
        model = estimator.fit(train, validation_data=valid)
        model.save(output)
    else:
        fit = fit_feedback_history if feedback else fit_input_history
        model, trace = fit(train, validation_data=valid, max_order=max_order)
        if isinstance(model, FeedbackHistoryModel):
            payload = {"rules": model.startup.rules, "recurrence": model.recurrence}
        else:
            payload = {"rules": model.rules}
        payload["n_inputs"] = len(bounds)
        payload["order_search"] = trace
        (output / "history.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n"
        )
    return model
