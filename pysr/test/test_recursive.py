"""Mechanism tests. Scripted search results are fixtures, not recovery evidence."""

import json
import subprocess
import sys

import numpy as np
import pytest

from pysr.recursive import RecursivePySRRegressor, backend
from pysr.recursive.expressions import (
    Node,
    abstract,
    compress,
    constant,
    cost,
    definition,
    dependencies,
    description_length,
    evaluate,
    expand,
    size,
)
from pysr.recursive.mining import mine


def var(i):
    return Node("variable", i)


def call(op, *args):
    return Node("primitive", op, args)


def square(n):
    return call("*", n, n)


def norm(x, y):
    return call("+", square(x), square(y))


def build(tree, library=None, precision=64):
    body, binding = abstract(tree)
    return definition(
        body, len(binding), library or {}, {"+", "-", "*", "/"}, precision
    )


def test_alpha_equivalence_and_support():
    left, right = norm(var(0), var(1)), norm(var(3), var(4))
    assert abstract(left)[0] == abstract(right)[0]
    assert abstract(right)[1] == (3, 4)
    four = call("+", call("*", var(0), var(1)), call("*", var(2), var(3)))
    assert abstract(four)[0] != abstract(left)[0]
    tree = call("-", left, right)
    row = {"id": tree.key, "tree": tree, "loss": 0.2}
    proposals = mine(
        [row, row],
        {},
        {"*", "+", "-"},
        64,
        max_arity=4,
        max_depth=2,
        max_proposals=40,
        max_expanded_size=100,
    )
    d, ev = next((d, ev) for _, d, ev in proposals if d.body == abstract(left)[0])
    assert ev["bindings"] == [(0, 1), (3, 4)]
    assert ev["occurrences"] == {row["id"]: 2}
    assert compress(tree, d).children[1].children == (var(3), var(4))
    assert compress(four, d) == four


@pytest.mark.parametrize("precision", [32, 64])
def test_nested_composition_domain_and_registration(precision):
    from pysr import jl

    X = np.array([[1, 2, 3], [2, 4, 0]], dtype=f"float{precision}")
    d = build(norm(var(0), var(1)), precision=precision)
    library = {d.name: d}
    expr = call(
        "/",
        Node("learned", d.name, (call("-", var(0), var(1)), square(var(2)))),
        var(2),
    )
    higher = build(expr, library, precision)
    library[higher.name] = higher
    compressed = compress(expr, higher)
    assert higher.depth == 2 and higher.dependencies == (d.name,)
    expanded = expand(compressed, library, 128)
    assert expanded == expand(expr, library, 128)
    pred = evaluate(compressed, X, library)
    np.testing.assert_equal(pred, evaluate(expanded, X, {}))
    assert pred.dtype == X.dtype and np.isnan(pred[1])
    assert size(compressed, library) == sum(1 for _ in expanded.walk())
    with pytest.raises(ValueError, match="limit"):
        expand(compressed, library, size(compressed, library) - 1)
    for op in (d, higher):
        backend.register(op)
    for i, row in enumerate(X):
        args = ", ".join(f"Float{precision}({v})" for v in row)
        np.testing.assert_equal(float(jl.seval(f"{higher.name}({args})")), pred[i])
    assert dependencies([compressed], library) == {d.name, higher.name}


def test_cost_and_invalid_definitions():
    tree = norm(var(0), var(1))
    d = build(tree)
    lib = {d.name: d}
    packed = compress(tree, d)
    assert description_length([packed], lib) > description_length([tree], {})
    assert (
        description_length([packed, packed], lib)
        == 2 * cost(packed) + d.definition_cost
    )
    assert description_length([tree], lib) == cost(tree)
    assert cost(constant(1.5, 64)) == 3
    with pytest.raises(ValueError, match="unbound"):
        definition(tree, 2, lib, {"*", "+"}, 64)
    with pytest.raises(ValueError, match="unknown"):
        definition(Node("learned", "future", (Node("argument", 0),)), 1, lib, {"*"}, 64)


def test_lifecycle_and_fresh_process(monkeypatch, tmp_path):
    from pysr.recursive import driver

    tree = norm(var(0), var(1))

    # Three trials: an extracted operator, an extracted composition, a later
    # backend model using the latter with arguments absent from its source.
    def search(X, y, *, active, library, **kwargs):
        if not active:
            yield tree, "front"
        elif len(active) == 1:
            yield (
                call("*", Node("learned", active[0], (var(0), var(1))), var(0)),
                "front",
            )
        else:
            latest = library[active[-1]]
            yield Node("learned", latest.name, (square(var(0)), var(1))), "front"

    monkeypatch.setattr(backend, "search", search)
    monkeypatch.setattr(backend, "register", lambda d: None)
    X = np.random.default_rng(5).normal(size=(30, 2))
    y = (X[:, 0] ** 4 + X[:, 1] ** 2) * X[:, 0] ** 2

    # Restrict fixture miner to the illustrated root of each search round.
    def roots(rows, lib, primitives, precision, **limits):
        row = max(rows, key=lambda r: r["round"])
        d = build(row["tree"], lib)
        return [((1,), d, {"sources": [row["id"]]})]

    monkeypatch.setattr(driver, "mine", roots)
    model = RecursivePySRRegressor(rounds=3, total_search_budget=7, grace_rounds=3).fit(
        X, y
    )
    assert max(d.depth for d in model.operator_library_.values()) == 2
    assert sum(e["iterations"] for e in model.discovery_history_) == 7
    assert model.export_model() != model.export_model(True)
    assert str(model).splitlines() == [
        "f1(a0, a1) = a0 * a0 + a1 * a1",
        "f2(a0, a1) = f1(a0, a1) * a0",
        "y = f2(x0 * x0, x1)",
    ]
    np.testing.assert_allclose(model.predict(X), y)
    model.save(tmp_path)
    code = """from pysr.recursive import RecursivePySRRegressor
import numpy as np, sys
model = RecursivePySRRegressor.load(sys.argv[1])
print(model.predict([[2,3]])[0])"""
    out = subprocess.check_output(
        [sys.executable, "-c", code, str(tmp_path)], text=True
    )
    assert float(out.strip().splitlines()[-1]) == 100

    def suggest(definition, earlier):
        if earlier:
            assert earlier == ("sum_squares(a0, a1) = a0 * a0 + a1 * a1",)
            assert "sum_squares(a0, a1) * a0" in definition
        return "sum_squares"

    named = model.format_model(name_operator=suggest)
    assert named.splitlines()[-2:] == [
        "f2(a0, a1) = sum_squares(a0, a1) * a0",
        "y = f2(x0 * x0, x1)",
    ]
    for invalid in ("y", "abs", "x0", "f2", "class", "two words", None):
        assert model.format_model(name_operator=lambda *_, label=invalid: label) == str(
            model
        )
    assert model.load(tmp_path).format_model() == model.format_model()
    data = json.loads((tmp_path / "model.json").read_text())
    assert data["splits"]["training"] != data["splits"]["selection"]


@pytest.mark.parametrize("reject", [True, False])
def test_fallback_retirement(monkeypatch, reject):
    tree = norm(var(0), var(1))
    called = []

    def search(X, y, *, active, **kwargs):
        called.append(tuple(active))
        yield tree, "front"

    def register(d):
        if reject:
            raise backend.RegistrationError("fixture rejection")

    monkeypatch.setattr(backend, "search", search)
    monkeypatch.setattr(backend, "register", register)
    X = np.arange(12.0).reshape(6, 2)
    model = RecursivePySRRegressor(rounds=2, total_search_budget=2, grace_rounds=1).fit(
        X, np.sum(X * X, axis=1)
    )
    assert bool(called[-1]) != reject
    statuses = [d["status"] for e in model.discovery_history_ for d in e["decisions"]]
    assert ("rejected" if reject else "retired") in statuses
    np.testing.assert_equal(model.predict(X), np.sum(X * X, axis=1))


def test_real_float32_ternary_seed():
    from pysr.recursive.expressions import render

    tree = call("+", call("*", var(0), var(1)), call("+", var(2), constant(0.25, 32)))
    d = build(tree, precision=32)
    backend.register(d)
    seed = Node("learned", d.name, (var(0), var(1), var(2)))
    X = np.random.default_rng(0).normal(size=(40, 3)).astype("float32")
    library = {d.name: d}
    stats = {}
    rows = list(
        backend.search(
            X,
            evaluate(seed, X, library),
            primitives={2: ["+", "*"]},
            active=[d.name],
            library=library,
            guesses=[render(seed, julia=True)],
            iterations=1,
            seed=1,
            precision=32,
            maxsize=10,
            statistics=stats,
        )
    )
    assert (seed, "front") in rows and stats["evaluations"] > 0


def test_archive_survives_retirement(monkeypatch, tmp_path):
    tree = norm(var(0), var(1))

    def search(X, y, *, active, library, **kwargs):
        yield tree, "front"
        if active:
            yield compress(tree, library[active[0]]), "population"

    monkeypatch.setattr(backend, "search", search)
    X = np.random.default_rng(5).normal(size=(30, 2))
    model = RecursivePySRRegressor(rounds=2, total_search_budget=2, grace_rounds=1).fit(
        X, np.sum(X * X, axis=1)
    )
    model.save(tmp_path)
    saved = model.load(tmp_path)
    archived = next(
        r["tree"]
        for r in saved.equations_
        if dependencies([r["tree"]], saved.operator_library_)
    )
    assert (
        saved.provenance_[
            next(iter(dependencies([archived], saved.operator_library_)))
        ]["status"]
        == "retired"
    )
    np.testing.assert_equal(
        evaluate(archived, X, saved.operator_library_), saved.predict(X)
    )


def test_guard_counts_repeated_composite_arguments_before_expansion():
    library = {}
    tree = square(var(0))
    d = build(tree)
    library[d.name] = d
    tree = var(0)
    for _ in range(40):
        tree = Node("learned", d.name, (tree,))
    assert size(tree, library) == 2**41 - 1
    with pytest.raises(ValueError, match="exceeds limit"):
        expand(tree, library, 256)


@pytest.mark.parametrize("precision", [32, 64])
def test_strict_conditional_in_learned_definition(precision):
    import sympy

    from pysr import jl

    # The last case contains a division by zero in the unselected branch.
    expr = call("where_positive", var(0), call("/", var(1), var(2)), var(3))
    body, binding = abstract(expr)
    d = definition(body, len(binding), {}, {"where_positive", "/"}, precision)
    lib = {d.name: d}
    packed = compress(expr, d)
    assert expand(packed, lib, 20) == expr
    x = np.array(
        [[1, 6, 2, -7], [-1, 6, 2, -7], [0, 6, 2, -7], [-1, 6, 0, 3]],
        dtype=f"float{precision}",
    )
    pred = evaluate(packed, x, lib)
    assert pred.dtype == x.dtype
    np.testing.assert_equal(pred, [3, -7, -7, np.nan])
    backend.register(d)
    for row, expected in zip(x, pred):
        args = ", ".join(f"Float{precision}({v})" for v in row)
        np.testing.assert_equal(float(jl.seval(f"{d.name}({args})")), expected)
    t, a, b, c = sympy.symbols("t a b c", real=True)
    assert backend.symbolic(d, lib, t, a, b, c) == sympy.Piecewise(
        (a / b, t > 0), (c, True)
    )


def test_conditional_seeds_fit_archive_fragments_under_bounds():
    from pysr.recursive.conditional_seeds import conditional_seeds

    rng = np.random.default_rng(17)
    X = rng.uniform(-1, 1, (600, 4))
    test = call("-", var(0), var(1))
    left = call("+", var(1), var(2))
    right = call("*", var(2), var(3))
    target = call("where_positive", test, left, right)
    archive = [{"id": n.key, "tree": n} for n in (test, left, right)]
    cfg = RecursivePySRRegressor(
        conditional_seed_pool=32, conditional_seed_mutations=False
    ).config
    y = evaluate(target, X, {})
    seeds, log = conditional_seeds(archive, X, y, [], {}, cfg, 42)
    assert seeds[0] == target
    assert log["rows"] == 512
    assert [f["sources"][0] for f in log["proposals"][0]["fragments"]] == [
        n.key for n in (test, left, right)
    ]
    limited, stats = conditional_seeds(
        archive, X, y, [], {}, dict(cfg, conditional_seed_pool=2), 42
    )
    assert target not in limited
    assert stats["fragments_evaluated"] == 2
    limited, _ = conditional_seeds(
        archive, X, y, [], {}, dict(cfg, max_expanded_size=5), 42
    )
    assert all(size(t, {}) <= 5 for t in limited)


def test_conditional_seeds_exclude_inactive_calls():
    from pysr.recursive.conditional_seeds import conditional_seeds

    d = build(square(var(0)))
    old = Node("learned", d.name, (var(0),))
    archive = [{"id": old.key, "tree": old}]
    X = np.arange(-3.0, 3.0)[:, None]
    cfg = RecursivePySRRegressor(
        conditional_seed_pool=8, conditional_seed_mutations=False
    ).config
    seeds, stats = conditional_seeds(archive, X, X[:, 0] ** 2, [], {d.name: d}, cfg, 7)
    assert stats["fragments_evaluated"] == 1
    assert not seeds


def test_conditional_seeds_recombine_leaves_without_expression_templates():
    from pysr.recursive.conditional_seeds import conditional_seeds

    X = np.random.default_rng(19).uniform(-1, 1, (200, 3))
    x, y, z = (var(i) for i in range(3))
    tree = call("where_positive", call("*", x, y), call("+", y, z), call("-", x, z))
    archive = [{"id": n.key, "tree": n} for n in (x, y, z)]
    cfg = RecursivePySRRegressor(
        base_operators={2: ["+", "-", "*"], 3: ["where_positive"]},
        conditional_seed_pool=96,
    ).config
    seeds, stats = conditional_seeds(archive, X, evaluate(tree, X, {}), [], {}, cfg, 0)
    np.testing.assert_equal(evaluate(seeds[0], X, {}), evaluate(tree, X, {}))
    assert all(
        f["kind"] == "primitive_mutation" for f in stats["proposals"][0]["fragments"]
    )


def test_conditional_seed_requires_backend_return_to_enter_archive(monkeypatch):
    x, y, z = (var(i) for i in range(3))
    target = call("where_positive", x, y, z)
    calls = []

    def search(X, values, *, guesses, **kwargs):
        calls.append(guesses)
        for leaf in (x, y, z):
            yield leaf, "front"

    monkeypatch.setattr(backend, "search", search)
    X = np.random.default_rng(12).uniform(-1, 1, (50, 3))
    estimator = RecursivePySRRegressor(
        base_operators={3: ["where_positive"]},
        conditional_seed_pool=12,
        rounds=2,
        total_search_budget=2,
        max_learned_operators=0,
    ).fit(X, evaluate(target, X, {}))
    assert not calls[0]
    assert "where_positive(x0, x1, x2)" in calls[1]
    assert not any(row["tree"] == target for row in estimator.equations_)
    assert (
        estimator.discovery_history_[1]["conditional_seeding"]["proposals"][0]["id"]
        == target.key
    )


def test_conditional_branch_refinement_uses_configured_budget_and_grammar():
    from pysr.recursive.conditional_seeds import conditional_seeds

    X = np.random.default_rng(37).uniform(-1, 1, (170, 3))
    x, y, z = (var(i) for i in range(3))
    tree = call(
        "where_positive",
        call("*", x, y),
        call("-", x, z),
        call("+", call("*", z, z), y),
    )
    archive = [{"id": n.key, "tree": n} for n in (x, y, z)]
    cfg = RecursivePySRRegressor(
        base_operators={2: ["+", "-", "*"], 3: ["where_positive"]},
        conditional_seed_pool=96,
    ).config
    target = evaluate(tree, X, {})

    def run(**overrides):
        return conditional_seeds(archive, X, target, [], {}, dict(cfg, **overrides), 0)

    seeds, initial = run()
    assert all(np.any(evaluate(t, X, {}) != target) for t in seeds)
    assert not initial["branch_trials"]
    _, limited = run(conditional_branch_trials=3)
    assert limited["branch_trials"] == 3
    seeds, stats = run(conditional_branch_trials=768)
    np.testing.assert_array_equal(evaluate(seeds[0], X, {}), target)
    assert initial["partitions_evaluated"] == stats["partitions_evaluated"]
    assert 3 < stats["branch_trials"] <= 768
    trial = stats["proposals"][0]["fragments"][2]
    assert trial["kind"] == "branch_trial" and set(trial["sources"]) == {y.key, z.key}
    compact, _ = run(conditional_branch_trials=768, max_expanded_size=9)
    assert all(size(t, {}) <= 9 for t in compact)

    # A different target requires a composed condition and simple branches.
    target = evaluate(
        call("where_positive", call("+", call("*", x, x), z), y, z), X, {}
    )
    ordinary, _ = run(conditional_branch_trials=768)
    assert all(np.any(evaluate(t, X, {}) != target) for t in ordinary)
    extended, stats = run(
        conditional_branch_trials=768, conditional_predicate_trials=768
    )
    np.testing.assert_array_equal(evaluate(extended[0], X, {}), target)
    assert 0 < stats["extra_predicates"] <= stats["branch_trials"]
    _, small = run(conditional_branch_trials=10, conditional_predicate_trials=2)
    assert small["extra_predicates"] == 2


def test_optional_transferred_operand(monkeypatch, tmp_path):
    hint = norm(var(7), var(5))
    d = build(hint)

    def search(X, y, *, active, guesses, **kwargs):
        assert active == [d.name]
        # A two-slot operation can reuse a single input in different expressions.
        assert guesses == []
        yield Node("learned", d.name, (var(0), square(var(0)))), "population"

    monkeypatch.setattr(backend, "register", lambda d: None)
    monkeypatch.setattr(backend, "search", search)
    model = RecursivePySRRegressor(
        rounds=1, total_search_budget=1, base_operators={2: ["+", "*"]}
    )
    x = np.linspace(-1, 1, 20)[:, None]
    y = x[:, 0] ** 2 + x[:, 0] ** 4
    model.fit(
        x,
        y,
        validation_data=(x, y),
        operator_hints=(
            call("+", var(0), var(1)),
            call("/", var(0), var(0)),
            hint,
            hint,
        ),
    )
    assert model.provenance_[d.name]["status"] == "accepted"
    assert list(model.operator_library_) == [d.name]
    assert (
        sum(r["status"] == "rejected" for r in model.discovery_history_[0]["decisions"])
        == 2
    )
    model.save(tmp_path)
    np.testing.assert_allclose(model.load(tmp_path).predict(x), y)


@pytest.mark.parametrize("precision", [32, 64])
def test_atan2_in_composable_definition(precision):
    import sympy

    from pysr import jl
    from pysr.recursive.expressions import render

    expr = call("atan2", call("-", var(1), var(0)), var(2))
    body, slots = abstract(expr)
    op = definition(body, len(slots), {}, {"atan2", "-"}, precision)
    compact = compress(expr, op)
    data = np.array(
        [[0, 1, -1], [0, -1, -1], [0, 0, 0], [0, np.inf, 2]], dtype=f"float{precision}"
    )
    got = evaluate(compact, data, {op.name: op})
    assert got.dtype == data.dtype
    np.testing.assert_allclose(
        got, [3 * np.pi / 4, -3 * np.pi / 4, np.nan, np.nan], rtol=1e-6
    )
    assert render(expr, julia=True) == "atan2((x1 - x0), x2)"
    assert render(expr, aliases={}) == "atan2(x1 - x0, x2)"
    backend.register(op)
    for row, expected in zip(data, got):
        args = ", ".join(
            f"Float{precision}({str(float(row[i])).replace('inf', 'Inf')})"
            for i in slots
        )
        np.testing.assert_allclose(
            float(jl.seval(f"{op.name}({args})")), expected, rtol=1e-6
        )
    a, b, c = sympy.symbols("a b c", real=True)
    assert backend.symbolic(op, {op.name: op}, a, b, c) == sympy.atan2(a - b, c)
