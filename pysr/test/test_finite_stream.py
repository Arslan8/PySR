import itertools
import json

import pytest

from pysr.recursive.finite_stream import StreamMachine, fit_stream_machine


def test_delayed_outputs_and_reset():
    def episode(word):
        return ([0, 0] + list(word))[: len(word)]

    model = fit_stream_machine(episode, (0, 1))
    restored = StreamMachine.unpack(json.loads(json.dumps(model.pack())))
    assert len(restored.transitions) == 4
    for w in itertools.product((0, 1), repeat=7):
        assert restored.predict(w) == tuple(episode(w))


def test_ordered_lift_running_minimum():
    def episode(word):
        smallest = word[0]
        out = []
        for x in word:
            smallest = min(x, smallest)
            out.append(smallest)
        return out

    model = fit_stream_machine(episode, (0, 1))
    for w in itertools.product((-32768, 2, 32767), repeat=4):
        assert model.predict_ordered(w) == tuple(episode(w))
    assert model.predict_ordered(()) == ()


def test_budget_and_invalid_oracle():
    stats = {}
    assert (
        fit_stream_machine(lambda w: w, (0, 1), max_queries=1, statistics=stats) is None
    )
    assert stats["queries"] == 1 and stats["reason"] == "query budget"
    with pytest.raises(ValueError, match="one output"):
        fit_stream_machine(lambda w: (), (0, 1))


def test_hidden_state_with_short_random_challenges(tmp_path):
    from pysr.recursive.finite_stream import recover_discrete_callable

    memory = []

    def step(symbol):
        memory.append(symbol)
        return int(memory[-3:] == [1, 0, 1])

    run = tmp_path / "hidden"
    model = recover_discrete_callable(
        step,
        (0, 1),
        reset=memory.clear,
        output=run,
        checks=0,
        systematic_checks=24,
        max_states=4,
        max_queries=200,
    )
    assert len(model.transitions) == 3
    frozen = StreamMachine.load(run)
    assert (
        "input 1" in frozen.format_model()
        and "cell = next state / output" in frozen.format_model()
    )
    for word in itertools.product((0, 1), repeat=7):
        memory.clear()
        assert frozen.predict(word) == tuple(step(s) for s in word)
    stats = json.loads((run / "statistics.json").read_text())
    logs = [
        json.loads(line) for line in (run / "queries.jsonl").read_text().splitlines()
    ]
    assert stats["queries"] == len(logs)
    assert stats["symbols"] == sum(len(r["input"]) for r in logs)
    assert stats["counterexamples"][0] == {"word": [1, 0, 1], "kind": "systematic"}
    saved = json.loads((run / "stream.json").read_text())
    saved["transitions"][0][0][0] = 20
    (run / "stream.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="destination"):
        StreamMachine.load(run)


def test_stream_symbol_budget_stops_before_episode(tmp_path):
    from pysr.recursive.finite_stream import recover_discrete_callable

    calls = []
    run = tmp_path / "budget"
    model = recover_discrete_callable(
        lambda s: calls.append(s) or s,
        [0, 1],
        reset=lambda: None,
        output=run,
        max_symbols=3,
        max_queries=100,
    )
    assert model is None and not (run / "stream.json").exists()
    stats = json.loads((run / "statistics.json").read_text())
    assert len(calls) == stats["symbols"] == 2 and stats["reason"] == "symbol budget"


def test_stream_callable_logs_failure(tmp_path):
    from pysr.recursive.finite_stream import recover_discrete_callable

    def target(s):
        if s:
            raise RuntimeError("error in target")
        return 0

    run = tmp_path / "broken"
    with pytest.raises(RuntimeError, match="error in target"):
        recover_discrete_callable(target, (0, 1), reset=lambda: None, output=run)
    entries = [json.loads(l) for l in (run / "queries.jsonl").read_text().splitlines()]
    assert entries[0] == {"input": [0], "output": [0]}
    assert entries[-1]["input"] == [1] and entries[-1]["output"] == []
    assert "error in target" in entries[-1]["error"]


def test_cycle_probes_cover_windows_across_resets_within_allowance():
    from pysr.recursive.finite_stream import _window_words

    alphabet = (2, 4, 8)
    # 81 distinct windows and three symbols of overlap for each of 17 chunks.
    words = list(_window_words(alphabet, 8, 132))
    assert sum(map(len, words)) == 132
    assert all(len(w) <= 8 for w in words)
    windows = [w[i : i + 4] for w in words for i in range(len(w) - 3)]
    assert sorted(windows) == list(itertools.product(alphabet, repeat=4))
    assert list(_window_words((5,), 3, 9)) == [(5, 5, 5)]
    assert list(_window_words(alphabet, 1, 2)) == [(2,), (4,)]


def test_window_fill_preserves_prefix_and_spends_equal_budget():
    from pysr.recursive.finite_stream import _window_words

    alphabet = (0, 1, 2)
    plans = {
        mode: list(_window_words(alphabet, 32, 6600, fill=mode, seed=0))
        for mode in ("none", "random", "novel")
    }
    short = plans["none"]
    coverage = {}
    for mode, words in plans.items():
        assert words[: len(short)] == short
        assert all(len(w) <= 32 for w in words)
        coverage[mode] = {w[i : i + 8] for w in words for i in range(len(w) - 7)}
    assert sum(map(len, plans["random"])) == sum(map(len, plans["novel"])) == 6600
    assert len(coverage["none"]) < len(coverage["random"]) < len(coverage["novel"])
    assert plans["novel"] == list(
        _window_words(alphabet, 32, 6600, fill="novel", seed=0)
    )
    # The full first order is already exhausted at this maximum episode length.
    assert list(_window_words(alphabet, 1, 10, fill="novel")) == [(0,), (1,), (2,)]


def test_frozen_stream_verification_requires_closed_product():
    # A one-state table that always emits zero. The reference emits one
    # after two consecutive ones; a single test episode could miss this.
    model = StreamMachine((0, 1), (((0, 0), (0, 0)),))

    def transition(last, symbol):
        return symbol, int(last == symbol == 1)

    verdict = model.verify(0, transition)
    assert verdict["status"] == "counterexample"
    assert verdict["witness"] == (1, 1)
    assert (verdict["expected"], verdict["predicted"]) == (1, 0)
    assert model.verify(0, transition, max_pairs=1)["status"] == "inconclusive"
    assert model.verify(0, lambda state, symbol: (symbol, 0), max_pairs=2) == {
        "status": "equivalent",
        "pairs": 2,
        "edges": 4,
    }
    with pytest.raises(ValueError, match="max_pairs"):
        model.verify(0, transition, max_pairs=0)
