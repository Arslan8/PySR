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
