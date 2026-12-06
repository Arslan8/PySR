"""Opt-in staged search with an independent model-plus-library objective."""

from __future__ import annotations

import gzip
import hashlib
import json
import keyword
import re
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import backend
from .conditional_seeds import conditional_seeds
from .expressions import (
    PRIMITIVES,
    Node,
    abstract,
    compress,
    definition,
    dependencies,
    description_length,
    evaluate,
    expand,
    render,
    size,
    validate,
)
from .mining import mine


def versions():
    from pysr import jl

    return {
        "pysr": version("pysr"),
        "numpy": version("numpy"),
        "juliacall": version("juliacall"),
        "julia": str(jl.VERSION),
        "SymbolicRegression": str(jl.seval("pkgversion(SymbolicRegression)")),
    }


def fingerprint(*arrays):
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(str((a.shape, a.dtype.str)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def diverse(rows, limit):
    """Keep the best, then representatives of different sizes and root operators."""
    ordered = sorted(rows, key=lambda r: (r["score"], r["id"]))
    buckets = set()
    chosen, rest = [], []
    for row in ordered:
        tree = row["tree"]
        bucket = (
            row["compressed_size"],
            tree.kind,
            tree.value if tree.children else None,
        )
        (rest if bucket in buckets else chosen).append(row)
        buckets.add(bucket)
    return sorted((chosen + rest)[:limit], key=lambda r: (r["score"], r["id"]))


class RecursivePySRRegressor:
    """Learn scalar operators between fresh serial PySR searches. Budget is in iterations."""

    _supported_primitives = PRIMITIVES

    def __init__(
        self,
        *,
        base_operators=None,
        rounds=4,
        total_search_budget=40,
        max_learned_operators=6,
        max_operator_arity=4,
        max_operator_depth=3,
        archive_size=40,
        max_proposals=4,
        conditional_seed_pool=0,
        conditional_branch_trials=0,
        conditional_predicate_trials=0,
        conditional_seed_mutations=True,
        max_expanded_size=256,
        maxsize=24,
        grace_rounds=2,
        complexity_penalty=0.001,
        random_state=0,
        precision=64,
    ):
        if base_operators is None:
            base_operators = {2: ["+", "-", "*", "/"]}
        base_operators = {int(k): list(v) for k, v in base_operators.items()}
        self.config = {
            "base_operators": base_operators,
            "rounds": rounds,
            "total_search_budget": total_search_budget,
            "max_learned_operators": max_learned_operators,
            "max_operator_arity": max_operator_arity,
            "max_operator_depth": max_operator_depth,
            "archive_size": archive_size,
            "max_proposals": max_proposals,
            "conditional_seed_pool": conditional_seed_pool,
            "conditional_branch_trials": conditional_branch_trials,
            "conditional_predicate_trials": conditional_predicate_trials,
            "conditional_seed_mutations": conditional_seed_mutations,
            "max_expanded_size": max_expanded_size,
            "maxsize": maxsize,
            "grace_rounds": grace_rounds,
            "complexity_penalty": complexity_penalty,
            "random_state": random_state,
            "precision": precision,
        }
        self.primitives = {op for ops in base_operators.values() for op in ops}
        if not self.primitives or any(
            self._supported_primitives.get(op, (None,))[0] != k
            for k, ops in base_operators.items()
            for op in ops
        ):
            raise ValueError("unsupported primitive or incorrect arity")
        if (
            precision not in (32, 64)
            or not 1 <= rounds <= total_search_budget
            or min(
                archive_size,
                max_operator_arity,
                max_operator_depth,
                max_expanded_size,
                grace_rounds,
                max_proposals,
            )
            < 1
            or type(conditional_seed_pool) is not int
            or conditional_seed_pool < 0
            or type(conditional_branch_trials) is not int
            or conditional_branch_trials < 0
            or type(conditional_predicate_trials) is not int
            or conditional_predicate_trials < 0
            or type(conditional_seed_mutations) is not bool
            or max_learned_operators < 0
            or maxsize < 7
            or not np.isfinite(complexity_penalty)
            or complexity_penalty < 0
        ):
            raise ValueError("invalid discovery configuration")

    def _data(self, X, y):
        X, y = (np.asarray(a, dtype=f"float{self.config['precision']}") for a in (X, y))
        if (
            X.ndim != 2
            or min(X.shape) < 1
            or y.shape != (len(X),)
            or not np.isfinite(X).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("expected finite X[n,p], y[n]")
        return X, y

    _model_kind = "scalar"

    def _search(self, X, y, **kwargs):
        return backend.search(X, y, **kwargs)

    def _register(self, d):
        backend.register(d)

    def _compatible_seed(self, tree, active):
        return tree

    def _seed_text(self, tree):
        return render(tree, julia=True)

    def _seeds(self, active):
        seeds = {}
        for row in self.equations_[:8]:
            tree = row["tree"]
            flat = expand(
                tree, self.operator_library_, self.config["max_expanded_size"]
            )
            packed = (
                tree
                if dependencies([tree], self.operator_library_) <= set(active)
                else flat
            )
            for name in active:
                packed = compress(packed, self.operator_library_[name])
            for candidate in (packed, flat):
                candidate = self._compatible_seed(candidate, active)
                if (
                    candidate is not None
                    and sum(1 for _ in candidate.walk()) <= self.config["maxsize"]
                ):
                    seeds[candidate.key] = self._seed_text(candidate)
        return seeds

    def fit(self, X, y, *, validation_data=None, operator_hints=()):
        """Optionally trial primitive expression trees learned on related data."""
        started = time.monotonic()
        cfg = self.config
        X, y = self._data(X, y)
        if validation_data is None:
            if len(y) < 2:
                raise ValueError("a validation split requires at least two rows")
            order = np.random.default_rng(cfg["random_state"]).permutation(len(y))
            val, train = np.split(order, [max(1, len(y) // 5)])
            V, target, X, y = X[val], y[val], X[train], y[train]
        else:
            V, target = self._data(*validation_data)
        if V.shape[1] != X.shape[1]:
            raise ValueError("validation feature count differs")
        self.n_features_in_ = X.shape[1]
        self.split_ids_ = {
            "training": fingerprint(X, y),
            "selection": fingerprint(V, target),
        }
        initial, rejected = self._prepare_hints(operator_hints)
        return self._fit_rounds(
            X, y, V, target, started, initial=initial, rejected=rejected
        )

    def _prepare_hints(self, operator_hints):
        cfg = self.config
        initial, rejected = [], []
        for tree in operator_hints:
            if not isinstance(tree, Node):
                raise TypeError("operator hints must be expression nodes")
            evidence = {"source": "operator_hint", "source_tree": tree.key}
            variables = [n.value for n in tree.walk() if n.kind == "variable"]
            if any(type(index) is not int or index < 0 for index in variables):
                rejected.append(
                    {
                        **evidence,
                        "status": "rejected",
                        "reason": "invalid donor feature",
                    }
                )
                continue
            try:
                validate(
                    tree,
                    self.primitives,
                    {},
                    features=max(variables, default=-1) + 1,
                    precision=cfg["precision"],
                )
            except ValueError as exc:
                rejected.append({**evidence, "status": "rejected", "reason": str(exc)})
                continue
            body, bindings = abstract(tree)
            arity = len(bindings)
            if (
                not 1 <= arity <= cfg["max_operator_arity"]
                or body.kind != "primitive"
                or (
                    all(c.kind == "argument" for c in body.children)
                    and len(body.children) == arity
                )
                or not cfg["max_operator_depth"]
                or not cfg["max_learned_operators"]
                or sum(1 for _ in body.walk()) > cfg["max_expanded_size"]
            ):
                rejected.append(
                    {
                        **evidence,
                        "status": "rejected",
                        "reason": "operator bounds or trivial body",
                    }
                )
                continue
            d = definition(body, arity, {}, self.primitives, cfg["precision"])
            initial.append((d, evidence))
        return initial, rejected

    def _loss_scale(self, target):
        return float(np.var(target.astype(float))) or 1.0

    def _candidate_loss(self, tree, X, y, V, target, scale):
        library = self.operator_library_
        pred = evaluate(tree, V, library)
        with np.errstate(all="ignore"):
            loss = float(np.mean((pred.astype(float) - target) ** 2) / scale)
        return loss if np.isfinite(evaluate(tree, X, library)).all() else np.inf

    def _rewrite_matches(self, source, packed, V, trial):
        return np.array_equal(
            evaluate(source, V, self.operator_library_), evaluate(packed, V, trial)
        )

    def _fit_rounds(self, X, y, V, target, started, *, initial=(), rejected=()):
        cfg = self.config
        self.versions_ = versions()
        self.operator_library_ = {}
        self.discovery_history_ = []
        self.equations_ = []
        self.provenance_ = {}
        library = self.operator_library_
        active = []
        initial_decisions = list(rejected)
        for d, evidence in initial:
            if d.name in library:
                continue
            decision = dict(name=d.name, status="provisional", **evidence)
            if (
                len(active) < cfg["max_learned_operators"]
                and d.expanded_size <= cfg["max_expanded_size"]
            ):
                try:
                    self._register(d)
                except backend.RegistrationError as exc:
                    decision.update(status="rejected", reason=str(exc))
                else:
                    active.append(d.name)
            else:
                decision.update(status="rejected", reason="library or expansion bound")
            # Retain the inferred dimensions for flat prediction even on rejection.
            initial_decisions.append(decision)
            library[d.name] = d
            self.provenance_[d.name] = dict(round=-1, last_used=-1, **decision)
        scale = self._loss_scale(target)
        for index in range(cfg["rounds"]):
            iterations = cfg["total_search_budget"] // cfg["rounds"] + int(
                index < cfg["total_search_budget"] % cfg["rounds"]
            )
            seeds = self._seeds(active)
            if index == 0:
                for name in active:
                    d = library[name]
                    if d.arity > self.n_features_in_:
                        continue
                    seed = Node(
                        "learned",
                        name,
                        tuple(Node("variable", i) for i in range(d.arity)),
                    )
                    seeds[seed.key] = self._seed_text(seed)
            event = {
                "round": index,
                "seed": cfg["random_state"] + index,
                "iterations": iterations,
                "active": active.copy(),
                "guesses": seeds,
                "candidates": [],
                "decisions": [],
            }
            if (
                index
                and cfg["conditional_seed_pool"]
                and "where_positive" in self.primitives
            ):
                extra, event["conditional_seeding"] = conditional_seeds(
                    self.equations_, X, y, active, library, cfg, event["seed"]
                )
                for tree in extra:
                    seeds[tree.key] = self._seed_text(tree)
            if index == 0:
                event["decisions"].extend(initial_decisions)
            self.discovery_history_.append(event)
            pool = {r["tree"]: r for r in self.equations_}
            seen = set()
            for tree, origin in self._search(
                X,
                y,
                primitives=cfg["base_operators"],
                active=active,
                statistics=event,
                library=library,
                guesses=list(seeds.values()),
                iterations=iterations,
                seed=event["seed"],
                precision=cfg["precision"],
                maxsize=cfg["maxsize"],
            ):
                if tree in seen:
                    continue
                seen.add(tree)
                validate(
                    tree,
                    self.primitives,
                    library,
                    features=self.n_features_in_,
                    precision=cfg["precision"],
                )
                expanded = size(tree, library)
                if expanded > cfg["max_expanded_size"]:
                    continue
                loss = self._candidate_loss(tree, X, y, V, target, scale)
                if not np.isfinite(loss):
                    continue
                length = description_length([tree], library)
                row = {
                    "id": tree.key,
                    "tree": tree,
                    "round": index,
                    "origin": origin,
                    "loss": loss,
                    "score": loss + cfg["complexity_penalty"] * length,
                    "compressed_size": sum(1 for _ in tree.walk()),
                    "description_length": length,
                    "expanded_size": expanded,
                }
                pool.setdefault(tree, row)
                used = sorted(dependencies([tree], library))
                event["candidates"].append(
                    {
                        "id": tree.key,
                        "origin": origin,
                        "used": used,
                        "expression": render(tree),
                        "supplied_guess": tree.key in seeds,
                    }
                )
            self.equations_ = diverse(pool.values(), cfg["archive_size"])
            if not self.equations_:
                raise RuntimeError("no finite complete model returned")
            best = self.equations_[0]
            needed = dependencies([best["tree"]], library)
            event["best"] = best["id"]
            event["best_score"] = best["score"]
            self._update_status(active, needed, best, index, event)
            if index + 1 < cfg["rounds"] and cfg["max_learned_operators"]:
                self._propose(active, index, event, V)
        self.elapsed_seconds_ = time.monotonic() - started
        return self

    def _update_status(self, active, needed, best, index, event):
        cfg = self.config
        library = self.operator_library_
        for name in reversed(active.copy()):
            info = self.provenance_[name]
            if name in needed:
                if info["status"] != "accepted":
                    event["decisions"].append(
                        {"name": name, "status": "accepted", "model": best["id"]}
                    )
                info.update(status="accepted", last_used=index)
            elif (
                index - info["last_used"] >= cfg["grace_rounds"]
                or index == cfg["rounds"] - 1
            ):
                # Protect dependencies of younger trials before retiring an ancestor.
                if any(
                    name in dependencies([library[k].body], library)
                    for k in active
                    if k != name
                ):
                    continue
                info["status"] = "retired"
                active.remove(name)
                event["decisions"].append(
                    {
                        "name": name,
                        "status": "retired",
                        "reason": "outside winning model",
                    }
                )

    def _propose(self, active, index, event, V):
        cfg = self.config
        library = self.operator_library_
        proposals = mine(
            self.equations_,
            library,
            self.primitives,
            cfg["precision"],
            max_arity=cfg["max_operator_arity"],
            max_depth=cfg["max_operator_depth"],
            max_proposals=cfg["max_proposals"],
            max_expanded_size=cfg["max_expanded_size"],
        )
        admitted = 0
        for rank, d, evidence in proposals:
            decision = dict(name=d.name, body=d.body.pack(), gain=rank[0], **evidence)
            event["decisions"].append(decision)
            if admitted or len(active) >= cfg["max_learned_operators"]:
                decision.update(status="deferred", reason="trial capacity")
                continue
            if not set(d.dependencies) <= set(active):
                decision.update(status="rejected", reason="inactive dependency")
                continue
            source_id = evidence["sources"][0]
            source = next(r["tree"] for r in self.equations_ if r["id"] == source_id)
            packed = compress(source, d)
            trial = {**library, d.name: d}
            if packed == source or not self._rewrite_matches(source, packed, V, trial):
                decision.update(
                    status="rejected", reason="complete-model rewrite mismatch"
                )
                continue
            try:
                self._register(d)
            except backend.RegistrationError as exc:
                decision.update(status="rejected", reason=str(exc))
                continue
            library[d.name] = d
            active.append(d.name)
            admitted += 1
            decision.update(status="provisional")
            self.provenance_[d.name] = dict(
                round=index, last_used=index, status="provisional", **evidence
            )

    def predict(self, X):
        X = np.asarray(X, dtype=f"float{self.config['precision']}")
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError("expected a finite matrix with fitted feature count")
        return evaluate(self.equations_[0]["tree"], X, self.operator_library_)

    def export_model(self, expand_operators=False):
        tree = self.equations_[0]["tree"]
        if expand_operators:
            tree = expand(
                tree, self.operator_library_, self.config["max_expanded_size"]
            )
        return render(tree)

    def _display_name(self, definition):
        return None

    def format_model(self, *, name_operator=None):
        """Show the selected equation and the learned functions needed to evaluate it."""
        tree = self.equations_[0]["tree"]
        library = self.operator_library_
        used = dependencies([tree], library)
        names = sorted(used, key=lambda k: (library[k].depth, k))
        aliases = {name: f"f{i}" for i, name in enumerate(names, 1)}
        lines = []
        for name in names:
            d = library[name]
            known = self._display_name(d)
            if known and known not in aliases.values():
                aliases[name] = known
            args = ", ".join(f"a{i}" for i in range(d.arity))
            body = render(d.body, aliases=aliases)
            suffix = ""
            if d.body.kind == "indexed":
                from .indexed import IndexedOperator

                op = IndexedOperator.decode(d.body.value)
                lhs, body = op.equation([f"a{i}" for i in range(d.arity)]).split(" = ")
                suffix = lhs[1:]
            if name_operator is not None:
                proposal = name_operator(
                    f"{aliases[name]}({args}){suffix} = {body}", tuple(lines)
                )
                if (
                    isinstance(proposal, str)
                    and re.fullmatch(r"[a-z][a-z0-9_]{0,39}", proposal)
                    and not keyword.iskeyword(proposal)
                    and not re.fullmatch(r"[afx][0-9]+|y", proposal)
                    and proposal not in PRIMITIVES
                    and proposal not in aliases.values()
                ):
                    aliases[name] = proposal
            lines.append(f"{aliases[name]}({args}){suffix} = {body}")
        lines.append(f"y = {render(tree, aliases=aliases)}")
        return "\n".join(lines)

    def __str__(self):
        if not getattr(self, "equations_", None):
            return "RecursivePySRRegressor (unfitted)"
        return self.format_model()

    def save(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        definitions = [
            {
                "name": d.name,
                "body": d.body.pack(),
                "arity": d.arity,
                "dependencies": d.dependencies,
                "arguments": [f"a{i}" for i in range(d.arity)],
                "key": d.body.key,
                "type": f"float{d.precision}"
                if self._model_kind in ("scalar", "symbolic_history")
                else "tensor<float64>",
                "domain": "finite intermediates",
                "depth": d.depth,
                "definition_cost": d.definition_cost,
                "expanded_size": d.expanded_size,
            }
            for d in self.operator_library_.values()
        ]
        data = {
            "schema": 1,
            "model_kind": self._model_kind,
            "config": self.config,
            "versions": self.versions_,
            "splits": self.split_ids_,
            "features": self.n_features_in_,
            "definitions": definitions,
            "provenance": self.provenance_,
            "history": self.discovery_history_,
            "elapsed_seconds": self.elapsed_seconds_,
            "models": [dict(r, tree=r["tree"].pack()) for r in self.equations_],
        }
        with NamedTemporaryFile(mode="w", dir=path, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(data, stream, indent=2, allow_nan=False)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        temporary.replace(path / "model.json")

    @classmethod
    def load(cls, directory):
        path = Path(directory) / "model.json"
        if path.exists():
            data = json.loads(path.read_text())
        else:
            with gzip.open(path.with_suffix(".json.gz"), "rt") as stream:
                data = json.load(stream)
        if data["schema"] != 1 or data.get("model_kind", "scalar") != cls._model_kind:
            raise ValueError("unsupported registry schema")
        model = cls(**data["config"])
        model.n_features_in_ = data["features"]
        model.operator_library_ = {}
        for item in data["definitions"]:
            d = definition(
                Node.unpack(item["body"]),
                item["arity"],
                model.operator_library_,
                model.primitives,
                model.config["precision"],
            )
            # A declined indexed proposal still identifies the input buffer layout.
            layout_only = (
                d.body.kind == "indexed"
                and data["provenance"][d.name]["status"] == "rejected"
            )
            if d.name != item["name"] or (
                not layout_only and d.expanded_size > model.config["max_expanded_size"]
            ):
                raise ValueError("invalid stored definition")
            model.operator_library_[d.name] = d
        model.equations_ = []
        for row in data["models"]:
            tree = Node.unpack(row["tree"])
            validate(
                tree,
                model.primitives,
                model.operator_library_,
                features=model.n_features_in_,
                precision=model.config["precision"],
            )
            if (
                size(tree, model.operator_library_) > model.config["max_expanded_size"]
                or tree.key != row["id"]
            ):
                raise ValueError("invalid stored expression")
            model.equations_.append(dict(row, tree=tree))
        model.versions_, model.split_ids_ = data["versions"], data["splits"]
        model.discovery_history_, model.provenance_ = (
            data["history"],
            data["provenance"],
        )
        model.elapsed_seconds_ = data["elapsed_seconds"]
        return model
