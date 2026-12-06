"""Fit affine vector recurrences and select them by autonomous episode replay."""

import json
from itertools import (
    chain,
    combinations,
    combinations_with_replacement,
    islice,
    product,
)
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .expressions import Node, cost, evaluate, render, validate
from .history import _inputs


def _episodes(data):
    result = []
    for x, y in data:
        x, y = _inputs(x), np.asarray(y, dtype=float)
        if (
            y.ndim != 2
            or len(y) != len(x)
            or not len(x)
            or not y.shape[1]
            or not np.isfinite(y).all()
        ):
            raise ValueError("expected aligned finite input and output matrices")
        if result and (x.shape[1], y.shape[1]) != (
            result[0][0].shape[1],
            result[0][1].shape[1],
        ):
            raise ValueError("episode channel width changed")
        result.append((x, y))
    if not result:
        raise ValueError("expected at least one episode")
    return result


def _lagged(values, lag):
    if lag == 0:
        return values
    shifted = np.zeros_like(values)
    shifted[lag:] = values[:-lag]
    return shifted


def _design(train, p, q):
    return np.vstack(
        [
            np.column_stack(
                [
                    np.ones(len(x)),
                    *(_lagged(x, k) for k in range(p + 1)),
                    *(_lagged(y, k) for k in range(1, q + 1)),
                ]
            )
            for x, y in train
        ]
    )


def _harmonic_trials(train, targets, config, channels=None, affine=None):
    limit = min(config["max_harmonic_trials"], train[0][0].shape[1])
    if channels is None:
        channels = range(limit)
    if not channels:
        return
    p, q = config["max_input_lags"], config["max_feedback_lags"]
    if affine is None:
        affine = _design(train, p, q)
    scale = np.std(targets, axis=0)
    scaled = targets / np.where(scale > 0, scale, 1.0)
    upper = config["max_frequency"]
    grid = np.linspace(0.0, upper, 33)[1:]

    def residual(frequencies, channels, interaction=False):
        blocks = []
        for x, _ in train:
            features = _periodic_columns(x, zip(channels, frequencies), interaction)
            blocks.append(np.column_stack([_lagged(features, k) for k in range(p + 1)]))
        design = np.column_stack((affine, np.vstack(blocks)))
        weights = np.linalg.lstsq(design, scaled, rcond=None)[0]
        return (design @ weights - scaled).ravel()

    def refine(initial, channels, lo, hi, interaction=False):
        fitted = least_squares(
            residual,
            initial,
            args=(channels, interaction),
            bounds=(lo, hi),
            max_nfev=64,
            gtol=1e-14,
            ftol=1e-13,
            xtol=1e-13,
        )
        return min(
            (initial, fitted.x),
            key=lambda w: np.linalg.norm(residual(w, channels, interaction)),
        )

    singles = []
    for channel in channels:
        with np.errstate(over="ignore"):
            if any(not np.isfinite(x[:, channel] * upper).all() for x, _ in train):
                continue
        i = int(np.argmin([np.linalg.norm(residual([w], [channel])) for w in grid]))
        lo = grid[i - 1] if i else 0.0
        hi = grid[min(i + 1, len(grid) - 1)]
        frequency = float(refine([grid[i]], [channel], lo, hi)[0])
        singles.append((channel, frequency))
        yield {"harmonic": (channel, frequency)}

    for first, second in islice(
        combinations(singles, 2), config["max_harmonic_pair_trials"]
    ):
        channels, starts = zip(first, second)
        frequencies = refine(starts, channels, 0.0, upper)
        yield {"harmonics": tuple(zip(channels, map(float, frequencies)))}

    for first, second in islice(
        combinations(singles, 2), config["max_interaction_trials"]
    ):
        channels, starts = zip(first, second)
        coarse = grid[3::4]
        # Refine a representative of each frequency quadrant. A single best
        # grid point can favor an alias when one marginal effect is weak.
        bands = np.array_split(coarse, 2)
        seeds = [starts]
        for left, right in product(bands, repeat=2):
            seeds.append(
                min(
                    product(left, right),
                    key=lambda w: np.linalg.norm(residual(w, channels, True)),
                )
            )
        frequencies = min(
            (refine(w, channels, 0.0, upper, True) for w in seeds),
            key=lambda w: np.linalg.norm(residual(w, channels, True)),
        )
        yield {"interacting_harmonics": tuple(zip(channels, map(float, frequencies)))}


def _operand_trees(width):
    leaves = [Node("variable", i) for i in range(width)]
    nodes = list(leaves)
    # Enumerate binary trees in layers. A depth-two tree has at least one
    # child from the preceding layer.
    previous = 0
    for _ in range(2):
        boundary = len(nodes)
        for i in range(boundary):
            for j in range(boundary):
                if max(i, j) < previous:
                    continue
                for op in ("+", "-", "*"):
                    if (op != "-" and j < i) or (op == "-" and i == j):
                        continue
                    node = Node("primitive", op, (nodes[i], nodes[j]))
                    yield node
                    nodes.append(node)
        previous = boundary


def _expression_phase_trials(train, targets, config):
    budget = config["max_phase_expressions"]
    if not budget:
        return
    x = np.vstack([x for x, _ in train])
    nuisance = _design(train, config["max_input_lags"], config["max_feedback_lags"])
    u, s, _ = np.linalg.svd(nuisance, full_matrices=False)
    basis = u[:, s > np.finfo(float).eps * max(nuisance.shape) * s[0]]
    target = targets - basis @ (basis.T @ targets)
    scales = np.std(targets, axis=0)
    target /= np.where(scales > 0, scales, 1.0)
    shortlist = []
    for index, tree in enumerate(islice(_operand_trees(x.shape[1]), budget)):
        q = evaluate(tree, x, {})
        with np.errstate(over="ignore"):
            if not np.isfinite(q * config["max_frequency"]).all() or q.min() == q.max():
                continue
        error = np.inf
        for frequency in np.linspace(0.0, config["max_frequency"], 9)[1:]:
            phase = frequency * q
            columns = np.column_stack((np.sin(phase), np.cos(phase)))
            columns -= basis @ (basis.T @ columns)
            weights = np.linalg.lstsq(columns, target, rcond=None)[0]
            error = min(error, np.linalg.norm(target - columns @ weights))
        shortlist.append((error, index, tree))
        shortlist.sort(key=lambda item: item[:2])
        del shortlist[4:]
    for _, _, tree in shortlist:
        augmented = [(np.column_stack((x, evaluate(tree, x, {}))), y) for x, y in train]
        for feature in _harmonic_trials(
            augmented, targets, config, channels=(x.shape[1],), affine=nuisance
        ):
            yield {"operand": tree, **feature}


def _product_phase_trials(train, targets, config):
    width = train[0][0].shape[1]
    pairs = combinations_with_replacement(range(width), 2)
    for pair in islice(pairs, config["max_product_phase_trials"]):
        with np.errstate(over="ignore", invalid="ignore"):
            augmented = [(_with_product(x, pair), y) for x, y in train]
        if any(not np.isfinite(x).all() for x, _ in augmented):
            continue
        for feature in _harmonic_trials(augmented, targets, config, channels=(width,)):
            yield {"product": pair, **feature}


def _with_product(x, pair):
    i, j = pair
    return np.column_stack((x, x[:, i] * x[:, j]))


def _periodic_columns(x, terms, interaction=False):
    columns = []
    for channel, frequency in terms:
        phase = frequency * x[:, channel]
        columns.extend((np.sin(phase), np.cos(phase)))
    if interaction:
        columns.extend(a * b for a, b in product(columns[:2], columns[2:]))
    return np.column_stack(columns)


def _terms(feature):
    if "harmonic" in feature:
        return (feature["harmonic"],)
    return feature.get("harmonics", feature.get("interacting_harmonics", ()))


class VectorAffineHistoryRegressor:
    """Search bounded input/output lag orders and diagonal or full feedback matrices.

    Inputs and outputs before reset are zero. Each predict call starts a new
    episode. The selection objective is mean per-channel normalized squared
    rollout error plus a penalty per fitted scalar coefficient.
    """

    def __init__(
        self,
        *,
        max_input_lags=0,
        max_feedback_lags=2,
        coupled=True,
        penalty=1e-7,
        max_product_trials=0,
        max_harmonic_trials=0,
        max_frequency=16.0,
        max_harmonic_pair_trials=0,
        max_interaction_trials=0,
        max_product_phase_trials=0,
        max_phase_expressions=0,
    ):
        if any(
            type(v) is not int or v < 0
            for v in (
                max_input_lags,
                max_feedback_lags,
                max_product_trials,
                max_harmonic_trials,
                max_harmonic_pair_trials,
                max_interaction_trials,
                max_product_phase_trials,
                max_phase_expressions,
            )
        ):
            raise ValueError("lag and trial bounds must be nonnegative integers")
        if type(coupled) is not bool or not np.isfinite(penalty) or penalty < 0:
            raise ValueError("invalid coupling or complexity penalty")
        if not np.isfinite(max_frequency) or max_frequency <= 0:
            raise ValueError("expected a positive finite frequency bound")
        self.config = {
            "max_input_lags": max_input_lags,
            "max_feedback_lags": max_feedback_lags,
            "coupled": coupled,
            "penalty": penalty,
            "max_product_trials": max_product_trials,
            "max_harmonic_trials": max_harmonic_trials,
            "max_harmonic_pair_trials": max_harmonic_pair_trials,
            "max_frequency": float(max_frequency),
            "max_interaction_trials": max_interaction_trials,
            "max_product_phase_trials": max_product_phase_trials,
            "max_phase_expressions": max_phase_expressions,
        }

    def fit(self, episodes, *, validation_data):
        train, valid = map(_episodes, (episodes, validation_data))
        nx, ny = train[0][0].shape[1], train[0][1].shape[1]
        if (nx, ny) != (valid[0][0].shape[1], valid[0][1].shape[1]):
            raise ValueError("training and selection channel counts differ")
        targets = np.vstack([y for _, y in train])
        var = np.var(np.vstack([y for _, y in valid]), axis=0)
        scale = np.where(var > 0, var, 1.0)
        pairs = islice(
            combinations_with_replacement(range(nx), 2),
            self.config["max_product_trials"],
        )
        best = None
        history = []
        for feature in chain(
            ({},),
            ({"product": pair} for pair in pairs),
            _harmonic_trials(train, targets, self.config),
            _product_phase_trials(train, targets, self.config),
            _expression_phase_trials(train, targets, self.config),
        ):
            pair = feature.get("product")
            harmonics = _terms(feature)
            interaction = "interacting_harmonics" in feature
            with np.errstate(over="ignore", invalid="ignore"):
                tr = [
                    (
                        self._augment(
                            x, pair, harmonics, interaction, feature.get("operand")
                        ),
                        y,
                    )
                    for x, y in train
                ]
                va = [
                    (
                        self._augment(
                            x, pair, harmonics, interaction, feature.get("operand")
                        ),
                        y,
                    )
                    for x, y in valid
                ]
            if any(not np.isfinite(x).all() for x, _ in tr + va):
                history.append(
                    {
                        **{
                            k: v.pack() if k == "operand" else v
                            for k, v in feature.items()
                        },
                        "status": "invalid_feature",
                    }
                )
                continue
            winner, records = self._fit_orders(tr, va, targets, scale, feature)
            history.extend(records)
            if winner is not None and (best is None or winner[0] < best[0]):
                best = (*winner, feature)
        if best is None:
            raise ValueError("no identifiable finite vector recurrence")
        self.intercept_, self.input_weights_, self.feedback_weights_ = best[1]
        self.phase_operand_ = best[2].get("operand")
        self.product_ = best[2].get("product")
        self.harmonics_ = _terms(best[2])
        self.interaction_ = "interacting_harmonics" in best[2]
        self.history_ = history
        return self

    @property
    def harmonic_(self):
        """Return the single selected harmonic for one-channel models."""
        return self.harmonics_[0] if len(self.harmonics_) == 1 else None

    @staticmethod
    def _augment(x, pair, harmonics, interaction, operand):
        if operand is not None:
            q = evaluate(operand, x, {})
            phase = harmonics[0][1] * q
            return np.column_stack((x, np.sin(phase), np.cos(phase)))
        if pair is not None:
            x = _with_product(x, pair)
        if harmonics:
            x = np.column_stack((x, _periodic_columns(x, harmonics, interaction)))
        return x

    def _fit_orders(self, train, valid, targets, scale, feature):
        nx, ny = train[0][0].shape[1], targets.shape[1]
        best = None
        history = []
        for p in range(self.config["max_input_lags"] + 1):
            for q in range(self.config["max_feedback_lags"] + 1):
                design = _design(train, p, q)
                split = 1 + (p + 1) * nx
                for full in (
                    (False, True)
                    if q and ny > 1 and self.config["coupled"]
                    else (False,)
                ):
                    entry = {
                        "input_lags": p,
                        "feedback_lags": q,
                        "feedback": "full" if full else ("diagonal" if q else "none"),
                    }
                    entry.update(
                        {
                            k: v.pack() if k == "operand" else list(v)
                            for k, v in feature.items()
                        }
                    )
                    history.append(entry)
                    coefficients = np.zeros((design.shape[1], ny))
                    count = 0
                    for j in range(ny):
                        cols = (
                            np.arange(design.shape[1])
                            if full
                            else np.r_[np.arange(split), split + j + ny * np.arange(q)]
                        )
                        coef, _, rank, _ = np.linalg.lstsq(
                            design[:, cols], targets[:, j], rcond=None
                        )
                        if rank != len(cols):
                            break
                        coefficients[cols, j] = coef
                        count += len(cols)
                    else:
                        params = (
                            coefficients[0].copy(),
                            coefficients[1:split].reshape(p + 1, nx, ny).copy(),
                            coefficients[split:].reshape(q, ny, ny).copy(),
                        )
                        with np.errstate(over="ignore", invalid="ignore"):
                            residuals = np.vstack(
                                [self._rollout(x, *params) - y for x, y in valid]
                            )
                            error = float(np.mean(residuals**2 / scale))
                        if not np.isfinite(error):
                            entry["status"] = "invalid_rollout"
                            continue
                        score = error + self.config["penalty"] * (
                            count
                            + int("product" in feature)
                            + (cost(feature["operand"]) if "operand" in feature else 0)
                            + 4 * len(_terms(feature))
                            + 4 * int("interacting_harmonics" in feature)
                        )
                        entry.update(
                            normalized_mse=error, score=score, coefficients=count
                        )
                        if best is None or score < best[0]:
                            best = score, params
                        continue
                    entry["status"] = "underidentified"
        return best, history

    @staticmethod
    def _rollout(x, intercept, inputs, feedback):
        y = np.tile(intercept, (len(x), 1))
        for lag, matrix in enumerate(inputs):
            if lag < len(x):
                y[lag:] += x[: len(x) - lag] @ matrix
        for i in range(len(x)):
            for lag in range(min(i, len(feedback))):
                y[i] += y[i - lag - 1] @ feedback[lag]
        return y

    def predict(self, x):
        x = _inputs(x)
        if (
            x.shape[1]
            + int(self.product_ is not None)
            + 2 * len(self.harmonics_)
            + 4 * int(self.interaction_)
            != self.input_weights_.shape[1]
        ):
            raise ValueError("input width differs from fitted model")
        return self._rollout(
            self._augment(
                x,
                self.product_,
                self.harmonics_,
                self.interaction_,
                self.phase_operand_,
            ),
            self.intercept_,
            self.input_weights_,
            self.feedback_weights_,
        )

    def format_model(self):
        terms = ["c", "B0 @ x[t]"] + [
            f"B{k} @ x[t-{k}]" for k in range(1, len(self.input_weights_))
        ]
        terms += [f"A{k} @ y[t-{k}]" for k in range(1, len(self.feedback_weights_) + 1)]
        lines = ["y[t] = " + " + ".join(terms), f"c = {self.intercept_.tolist()}"]
        for prefix, start, weights in (
            ("B", 0, self.input_weights_),
            ("A", 1, self.feedback_weights_),
        ):
            lines.extend(
                f"{prefix}{k} = {matrix.T.tolist()}"
                for k, matrix in enumerate(weights, start)
            )
        if self.product_ is not None and not self.harmonics_:
            i, j = self.product_
            lines[0] = lines[0].replace("@ x[", "@ z[")
            lines.insert(1, f"z[t] = concat(x[t], x[t][{i}] * x[t][{j}])")
        if self.harmonics_:
            lines[0] = lines[0].replace("@ x[", "@ z[")
            expressions = [
                f"{fn}({w} * x[t][{j}])"
                for j, w in self.harmonics_
                for fn in ("sin", "cos")
            ]
            if self.product_ is not None:
                i, j = self.product_
                w = self.harmonics_[0][1]
                expressions = ["q[t]", f"sin({w} * q[t])", f"cos({w} * q[t])"]
                lines.insert(1, f"q[t] = x[t][{i}] * x[t][{j}]")
            if self.phase_operand_ is not None:
                w = self.harmonics_[0][1]
                expressions = [f"sin({w} * q[t])", f"cos({w} * q[t])"]
                lines.insert(1, f"q[t] = {render(self.phase_operand_)}")
            if self.interaction_:
                expressions.extend(
                    f"{a} * {b}" for a, b in product(expressions[:2], expressions[2:])
                )
            lines.insert(1, "z[t] = concat(x[t], " + ", ".join(expressions) + ")")
        return "\n".join(lines)

    def save(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        data = {
            "schema": 7,
            "operand": self.phase_operand_.pack()
            if self.phase_operand_ is not None
            else None,
            "interaction": self.interaction_,
            "harmonics": self.harmonics_,
            "product": self.product_,
            "config": self.config,
            "intercept": self.intercept_.tolist(),
            "input_weights": self.input_weights_.tolist(),
            "feedback_weights": self.feedback_weights_.tolist(),
            "search": self.history_,
        }
        (path / "vector_history.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )

    @classmethod
    def load(cls, directory):
        data = json.loads((Path(directory) / "vector_history.json").read_text())
        if data["schema"] not in (1, 2, 3, 4, 5, 6, 7):
            raise ValueError("unsupported vector history schema")
        model = cls(**data["config"])
        c, b, a = (
            np.asarray(data[k], dtype=float)
            for k in ("intercept", "input_weights", "feedback_weights")
        )
        if (
            c.ndim != 1
            or not len(c)
            or b.ndim != 3
            or not b.shape[0]
            or not b.shape[1]
            or b.shape[2] != len(c)
        ):
            raise ValueError("invalid stored input coefficients")
        if a.shape == (0,):
            a = a.reshape(0, len(c), len(c))
        if (
            a.ndim != 3
            or a.shape[1:] != (len(c), len(c))
            or len(a) > model.config["max_feedback_lags"]
            or len(b) - 1 > model.config["max_input_lags"]
            or (
                not model.config["coupled"]
                and np.any(a[:, ~np.eye(len(c), dtype=bool)])
            )
            or not all(np.isfinite(m).all() for m in (c, b, a))
        ):
            raise ValueError("invalid stored recurrence")
        pair = data["product"] if data["schema"] >= 2 else None
        if data["schema"] >= 4:
            terms = data["harmonics"]
        elif data["schema"] == 3 and data["harmonic"] is not None:
            terms = [data["harmonic"]]
        else:
            terms = []
        interaction = data["interaction"] if data["schema"] >= 5 else False
        if type(interaction) is not bool:
            raise ValueError("invalid stored interaction")
        if (
            not isinstance(terms, list)
            or len(terms) > 2
            or (terms and pair is not None and (data["schema"] < 6 or len(terms) != 1))
            or (
                interaction
                and (len(terms) != 2 or not model.config["max_interaction_trials"])
            )
            or (
                not interaction
                and len(terms) == 2
                and not model.config["max_harmonic_pair_trials"]
            )
        ):
            raise ValueError("invalid stored harmonic list")
        width = b.shape[1] - 2 * len(terms) - 4 * int(interaction)
        if pair is not None:
            width -= 1
            budget = "max_product_phase_trials" if terms else "max_product_trials"
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(type(i) is not int for i in pair)
                or not 0 <= pair[0] <= pair[1] < width
                or not model.config[budget]
            ):
                raise ValueError("invalid stored input product")
            pair = tuple(pair)
        operand = None
        if data["schema"] >= 7 and data["operand"] is not None:
            operand = Node.unpack(data["operand"])
            validate(operand, ("+", "-", "*"), {}, features=width)
            if (
                pair is not None
                or len(terms) != 1
                or not model.config["max_phase_expressions"]
                or operand.kind != "primitive"
                or any(n.kind not in ("variable", "primitive") for n in operand.walk())
                or any(
                    grand.children
                    for child in operand.children
                    for grand in child.children
                )
            ):
                raise ValueError("invalid stored phase operand")
        prior = -1
        for term in terms:
            if (
                not isinstance(term, list)
                or len(term) != 2
                or type(term[0]) is not int
                or ((pair is not None or operand is not None) and term[0] != width)
                or (
                    pair is None
                    and operand is None
                    and not prior
                    < term[0]
                    < min(width, model.config["max_harmonic_trials"])
                )
                or type(term[1]) not in (float, int)
                or not 0 < term[1] <= model.config["max_frequency"]
            ):
                raise ValueError("invalid stored harmonic")
            prior = term[0]
        model.interaction_ = interaction
        model.harmonics_ = tuple(tuple(term) for term in terms)
        model.phase_operand_ = operand
        model.product_ = pair
        model.intercept_, model.input_weights_, model.feedback_weights_ = c, b, a
        model.history_ = data["search"]
        return model
