"""Portable Julia programs, backend reuse and durable sessions."""

import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pysr import PySRRegressor, jl
from pysr.components import LearnedComponent, RecoverySession
from pysr.components.program import DOMAIN, _module, definition, identity


def component(body, arity, p=32, helpers=()):
    d = definition(body, arity, p)
    key = identity(d)
    defs = {k: v for c in helpers for k, v in c.manifest["definitions"].items()}
    defs[key] = d
    return LearnedComponent(
        {
            "schema": 1,
            "kind": "scalar",
            "entry": key,
            "definitions": defs,
            "alias": "example",
            "inputs": [f"x{i}" for i in range(arity)],
            "outputs": ["y"],
            "provenance": {},
            "domain": DOMAIN,
            "runtime_dependencies": [],
        }
    )


def model(**kw):
    config = {
        "operators": {2: ["+", "*"]},
        "model_selection": "accuracy",
        "niterations": 4,
        "populations": 3,
        "population_size": 32,
        "ncycles_per_iteration": 40,
        "maxsize": 9,
        "random_state": 1,
        "deterministic": True,
        "parallelism": "serial",
        "progress": False,
        "verbosity": 0,
        "temp_equation_file": True,
    }
    return PySRRegressor(**{**config, **kw})


def test_two_process_search_and_standalone(tmp_path):
    directory = tmp_path / "session"
    script = Path(__file__).resolve().parents[2] / "examples/component_session.py"

    def run(task):
        output = subprocess.check_output(
            [sys.executable, str(script), str(directory), task], text=True
        )
        return json.loads(output.splitlines()[-1])

    donor = run("donor")
    before = json.loads((directory / "session.json").read_text())
    result = run("recipient")
    assert result["guesses"] is None
    assert result["dependency_ids"] == [donor["program"]]
    assert result["max_error"] == 0
    assert result["predict_error"] < 1e-5
    session = RecoverySession.open_or_create(directory, target_id="example-target-v1")
    assert len(session.snapshot()["runs"]) == 2
    for k, v in before["runs"].items():
        assert session.snapshot()["runs"][k] == v
    (c,) = session.select_components([result["program"]])
    body = c.manifest["definitions"][c.id]["body"]
    assert body[:2] == ["call", donor["program"]]
    assert any(arg[:2] == ["op", "*"] for arg in body[2:])
    path = tmp_path / "portable"
    c.save(path)
    binary = str(jl.seval("joinpath(Sys.BINDIR, Base.julia_exename())"))
    code = f"include(ARGS[1]); @assert M_{c.id}.entry(1f0,2f0,4f0) === 20f0"
    subprocess.run(
        [
            binary,
            "--startup-file=no",
            "--project=@stdlib",
            "-e",
            code,
            str(path / "component.jl"),
        ],
        cwd=path,
        check=True,
    )


@pytest.mark.parametrize("precision", [32, 64])
def test_backend_selection_and_domain(precision):
    x = np.random.default_rng(442).uniform(0.3, 3, (128, 2)).astype(f"float{precision}")
    m = model(precision=precision, operators={2: ["/"]}, guesses=["x1 / x0"]).fit(
        x, x[:, 1] / x[:, 0]
    )
    c = m.export_component("division")
    assert m.get_best().name != 0
    small = m.export_component(index=0)
    assert small.id != c.id
    assert not small.manifest["definitions"][small.id]["dependencies"]
    np.testing.assert_allclose(m.predict(x), x[:, 1] / x[:, 0], rtol=1e-6)
    de = jl.SymbolicRegression.InterfaceDynamicExpressionsModule.DE
    from pysr.julia_helpers import jl_array

    tree = m.julia_state_[1].members[int(m.get_best().complexity) - 1].tree
    oracle = jl.seval("(expr, X, ops) -> expr(X, ops)")

    def reference(rows):
        return np.asarray(
            oracle(tree, jl_array(rows.T.copy()), m.julia_options_.operators)
        )

    np.testing.assert_array_equal(c.evaluate_julia(x), reference(x))
    singular = x[:2].copy()
    singular[0, 0] = 0
    np.testing.assert_array_equal(c.evaluate_julia(singular), reference(singular))
    assert de.get_tree(tree).degree == 2
    with pytest.raises(ValueError, match="precision"):
        model(precision=96 - precision).fit(x, x[:, 0], components=[c])


@pytest.mark.parametrize("p", [32, 64])
def test_constants_overflow_and_shared_calls(p):
    arg = ["arg", 0]
    d = component(["bits", struct.pack(">f" if p == 32 else ">d", -0.0).hex()], 3, p)
    assert np.signbit(d.evaluate_julia([1, 2, 3]))
    assert d.manifest["definitions"][d.id]["bindings"] == []
    square = component(["op", "square", arg], 1, p)
    assert np.isnan(square.evaluate_julia([np.finfo(f"float{p}").max]))
    sqrt = component(["op", "sqrt", arg], 1, p)
    assert np.isnan(sqrt.evaluate_julia([-1.0]))
    assert np.signbit(sqrt.evaluate_julia([-0.0]))
    b = component(
        ["op", "+", ["call", square.id, ["arg", 1]], ["call", square.id, arg]],
        2,
        p,
        [square],
    )
    root = component(["call", b.id, ["arg", 2], arg], 3, p, [b])
    assert root.evaluate_julia([3, 7, 4]) == 25
    assert root.manifest["definitions"][root.id]["bindings"] == [0, 2]
    assert root.source().count("function " + square.id + "(") == 1
    assert _module(root.source()) is _module(root.source())
    for method in ("cycle", "missing", "identity", "conflict"):
        m = root.manifest
        if method == "cycle":
            m["definitions"][root.id]["body"][1] = root.id
        elif method == "missing":
            del m["definitions"][square.id]
        elif method == "identity":
            m["definitions"][square.id]["body"] = arg
        else:
            m["definitions"][b.id]["precision"] = 96 - p
        with pytest.raises(ValueError):
            LearnedComponent(m)


def test_session_snapshot_copy_and_interruption(tmp_path, monkeypatch):
    sq = component(["op", "square", ["arg", 0]], 1)
    nested = component(["call", sq.id, ["arg", 1]], 2, helpers=[sq])
    a = RecoverySession.open_or_create(
        tmp_path / "one", target_id="hash1", metadata={"arch": "x"}
    )
    r = a.begin_run(seed=43)
    a.add(nested, run_id=r, task_id="t")
    before = a.snapshot()
    with pytest.raises(ValueError):
        RecoverySession.open_or_create(a.path, target_id="hash2")
    with pytest.raises(ValueError):
        RecoverySession.open_or_create(
            a.path, target_id="hash1", metadata={"arch": "y"}
        )
    b = RecoverySession.open_or_create(tmp_path / "two", target_id="hash2")
    other = b.begin_run()
    with pytest.raises(KeyError):
        b.import_from(a, [nested.id, "unknown"], run_id=other)
    assert not b.select_components()
    b.import_from(a, [nested.id], run_id=other)
    assert a.snapshot() == before
    shutil.move(a.path, tmp_path / "moved")
    assert (
        RecoverySession.open_or_create(tmp_path / "moved", target_id="hash1").snapshot()
        == before
    )
    session = RecoverySession.open_or_create(b.path, target_id=b.target_id)
    assert session.select_components()[0].evaluate_julia([1, 3]) == 9
    assert session.snapshot()["runs"][other]["tasks"][0]["source_target"] == "hash1"
    before = session.snapshot()

    def fail(*args):
        raise OSError("interrupted")

    monkeypatch.setattr("pysr.components.program.os.replace", fail)
    with pytest.raises(OSError):
        session.record(run_id=other, task_id="u", outcome="unresolved")
    assert session.snapshot() == before


def test_worker_nested_ternary_and_pickle(tmp_path):
    import pickle

    sq = component(["op", "square", ["arg", 0]], 1)
    root = component(
        ["op", "+", ["call", sq.id, ["arg", 2]], ["arg", 0]], 3, helpers=[sq]
    )
    x = np.random.default_rng(37).normal(size=(64, 3)).astype("f")
    guess = root.id + "(x1, x0, x2)"
    m = model(
        guesses=[guess],
        parallelism="multiprocessing",
        deterministic=False,
        procs=2,
        niterations=1,
    ).fit(x, x[:, 2] ** 2 + x[:, 1], components=[root, root])
    c = m.export_component()
    assert set(c.manifest["definitions"]) == {sq.id, root.id, c.id}
    assert np.max(abs(m.predict(x) - c.evaluate_julia(x))) < 1e-6
    p = tmp_path / "checkpoint.pkl"
    p.write_bytes(pickle.dumps(m))
    runner = "import pickle,sys; m=pickle.load(open(sys.argv[1],'rb')); c=m.export_component(); assert c.evaluate_julia([7,3,4])==19; assert m.predict([[7,3,4]])[0]==19"
    subprocess.run([sys.executable, "-c", runner, str(p)], check=True)


def test_selected_columns_and_unsupported_public_operators():

    x = np.random.default_rng(17).uniform(1, 4, (128, 3)).astype("float32")
    m = model(
        operators={1: ["sqrt"], 2: ["+"]}, guesses=["sqrt(c)"], select_k_features=1
    ).fit(x, np.sqrt(x[:, 2]), variable_names=["a", "b", "c"])
    c = m.export_component()
    assert c.manifest["inputs"] == ["a", "b", "c"]
    assert c.manifest["definitions"][c.id]["bindings"] == [2]
    np.testing.assert_array_equal(c.evaluate_julia(x), np.sqrt(x[:, 2]))
    assert np.isnan(c.evaluate_julia([1, 2, -1]))
    bad = model(
        operators={1: ["mycube(x) = x*x*x"], 2: ["+"]},
        guesses=["mycube(x0)"],
        extra_sympy_mappings={"mycube": lambda t: t**3},
    ).fit(x, x[:, 0] ** 3)
    with pytest.raises(ValueError, match="no portable definition"):
        bad.export_component()
    constant = model().fit(x, np.full(128, 2.5, dtype="f"))
    flat = constant.export_component(index=0)
    assert flat.manifest["definitions"][flat.id]["bindings"] == []
    np.testing.assert_array_equal(flat.evaluate_julia(x), constant.predict(x, index=0))


def test_compose_limits_and_atomic_vocabulary():
    leaf = ["arg", 0]
    d = component(["op", "+", leaf, leaf], 1)
    for _ in range(11):
        d = LearnedComponent.compose(
            inputs=["x"],
            precision=32,
            body=["op", "+", ["call", d.id, leaf], ["call", d.id, leaf]],
            components=[d],
        )
    with pytest.raises(ValueError, match="expanded expression"):
        LearnedComponent.compose(
            inputs=["x"],
            precision=32,
            body=["op", "+", ["call", d.id, leaf], ["call", d.id, leaf]],
            components=[d],
        )
    m = model(operators={1: [d.id]})
    x = np.ones((16, 1))
    with pytest.raises(ValueError, match="conflicts"):
        m.fit(x, x[:, 0], components=[d])
    assert not getattr(m, "_fit_components", ())
