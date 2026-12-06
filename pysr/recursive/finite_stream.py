"""Active finite-alphabet identification of deterministic resettable streams."""

import json
from collections import deque
from dataclasses import dataclass
from itertools import chain, count, islice, product
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class StreamMachine:
    alphabet: tuple
    transitions: tuple  # state zero is initial; cells hold (next state, output)

    @classmethod
    def load(cls, directory):
        """Restore a finite-alphabet stream table from a completed callable run."""
        path = Path(directory)
        manifest = json.loads((path / "manifest.json").read_text())
        if (
            manifest.get("schema") not in (1, 2)
            or manifest.get("kind") != "discrete_stream"
        ):
            raise ValueError("unsupported discrete stream manifest")
        model = cls.unpack(json.loads((path / "stream.json").read_text()))
        if (
            model.alphabet != tuple(map(_numerical_value, manifest["alphabet"]))
            or not model.alphabet
            or len(set(model.alphabet)) != len(model.alphabet)
            or not model.transitions
        ):
            raise ValueError("invalid stored stream alphabet or table")
        input_shape = manifest.get("input_shape", [])
        output_shape = manifest.get("output_shape", [])
        if any(_shape(_numerical_value(s)) != input_shape for s in model.alphabet):
            raise ValueError("invalid stored input shape")
        for row in model.transitions:
            if len(row) != len(model.alphabet):
                raise ValueError("invalid stored transition row")
            for dest, output in row:
                if type(dest) is not int or not 0 <= dest < len(model.transitions):
                    raise ValueError("invalid stored destination")
                if _shape(_numerical_value(output)) != output_shape:
                    raise ValueError("invalid stored output shape")
        return model

    def verify(self, initial_state, transition, *, max_pairs=100000):
        """Compare a frozen table against a deterministic reference on its alphabet.

        transition(state, symbol) returns (new_state, output). Reference states
        must be immutable hashable keys capturing all behavior after reset.
        """
        if type(max_pairs) is not int or max_pairs < 1:
            raise ValueError("max_pairs must be a positive integer")
        start = (initial_state, 0)
        queue = deque([start])
        parents = {start: None}
        edges = 0
        while queue:
            pair = queue.popleft()
            reference, inferred = pair
            for symbol, (destination, predicted) in zip(
                self.alphabet, self.transitions[inferred], strict=True
            ):
                following, expected = transition(reference, symbol)
                edges += 1
                expected = _freeze_vector(expected)
                if predicted != expected:
                    reverse_word = [symbol]
                    access = pair
                    while parents[access] is not None:
                        access, last = parents[access]
                        reverse_word.append(last)
                    return {
                        "status": "counterexample",
                        "witness": tuple(reversed(reverse_word)),
                        "expected": expected,
                        "predicted": predicted,
                        "edges": edges,
                    }
                after = (following, destination)
                if after not in parents:
                    if len(parents) >= max_pairs:
                        return {
                            "status": "inconclusive",
                            "reason": "pair budget",
                            "pairs": len(parents),
                            "edges": edges,
                        }
                    parents[after] = (pair, symbol)
                    queue.append(after)
        return {"status": "equivalent", "pairs": len(parents), "edges": edges}

    def factor_outputs(self):
        """Project a vector-output table into exact, reusable state machines.

        Channels inducing the same state partition share a transition table.
        Use the joint quotient when splitting costs more stored cells.
        """
        first_output = self.transitions[0][0][1]
        if not isinstance(first_output, tuple) or not first_output:
            raise ValueError("factoring requires fixed-width vector outputs")
        channels = tuple(range(len(first_output)))

        def partition(indices):
            classes = (0,) * len(self.transitions)
            while True:
                ids = {}
                refined = []
                for row in self.transitions:
                    signature = tuple(
                        (classes[dest], tuple(output[i] for i in indices))
                        for dest, output in row
                    )
                    refined.append(ids.setdefault(signature, len(ids)))
                refined = tuple(refined)
                if refined == classes:
                    return classes
                classes = refined

        def quotient(indices, classes):
            rows = {}
            for state, group in enumerate(classes):
                if group not in rows:
                    rows[group] = tuple(
                        (classes[dest], tuple(output[i] for i in indices))
                        for dest, output in self.transitions[state]
                    )
            return StreamMachine(self.alphabet, tuple(rows.values()))

        groups = {}
        for i in channels:
            groups.setdefault(partition((i,)), []).append(i)
        split = tuple(
            (tuple(indices), quotient(indices, classes))
            for classes, indices in groups.items()
        )
        if len(split) == 1:
            return StreamFactorization(split)
        joint = quotient(channels, partition(channels))
        split_cost = sum(
            len(f.transitions) * len(self.alphabet) * (1 + len(indices)) + len(indices)
            for indices, f in split
        )
        joint_cost = len(joint.transitions) * len(self.alphabet) * (1 + len(channels))
        return StreamFactorization(
            split if split_cost < joint_cost else ((channels, joint),)
        )

    def format_model(self):
        """Render the learned transition and output for each input in alphabet order."""
        lines = [
            "initial state = 0",
            "state | " + " | ".join(f"input {s!r}" for s in self.alphabet),
        ]
        for i, row in enumerate(self.transitions):
            cells = [f"{dest} / {output!r}" for dest, output in row]
            lines.append(f"{i} | " + " | ".join(cells))
        lines.append("cell = next state / output")
        return "\n".join(lines)

    def predict(self, word):
        symbols = {s: i for i, s in enumerate(self.alphabet)}
        state = 0
        result = []
        for s in word:
            state, y = self.transitions[state][symbols[_freeze_vector(s)]]
            result.append(y)
        return tuple(result)

    def predict_ordered(self, word):
        """Lift a binary machine via parallel threshold filters on a finite episode.

        This hypothesis needs independent validation on multilevel inputs.
        """
        if self.alphabet != (0, 1) or any(
            y not in (0, 1) for row in self.transitions for _, y in row
        ):
            raise ValueError("expected a binary-input, binary-output machine")
        word = tuple(word)
        levels = sorted(set(word))
        if not levels:
            return ()
        result = [levels[0]] * len(word)
        previous = (1,) * len(word)
        for level in levels[1:]:
            bits = self.predict(int(x >= level) for x in word)
            if any(high > low for high, low in zip(bits, previous)):
                raise ValueError("inconsistent threshold outputs")
            for i, bit in enumerate(bits):
                if bit:
                    result[i] = level
            previous = bits
        return tuple(result)

    def pack(self):
        return {"alphabet": self.alphabet, "transitions": self.transitions}

    @classmethod
    def unpack(cls, data):
        return cls(
            tuple(map(_freeze_vector, data["alphabet"])),
            tuple(
                tuple((dest, _freeze_vector(output)) for dest, output in row)
                for row in data["transitions"]
            ),
        )


@dataclass(frozen=True)
class StreamFactorization:
    """Exact projections of one frozen joint table, in original channel order."""

    factors: tuple  # (output channel indices, projected StreamMachine)

    def predict(self, word):
        word = tuple(map(_freeze_vector, word))
        width = sum(len(channels) for channels, _ in self.factors)
        output = [[None] * width for _ in word]
        for channels, machine in self.factors:
            for row, values in zip(output, machine.predict(word), strict=True):
                for i, value in zip(channels, values, strict=True):
                    row[i] = value
        return tuple(map(tuple, output))

    def format_model(self):
        return "\n\n".join(
            f"output channels {channels}\n{machine.format_model()}"
            for channels, machine in self.factors
        )


def _systematic_words(model, suffixes):
    """Extend a shortest access word to each reachable state, then probe its outputs."""
    access = {0: ()}
    queue = deque([0])
    while queue:
        state = queue.popleft()
        for symbol, (dest, _) in zip(model.alphabet, model.transitions[state]):
            if dest not in access:
                access[dest] = access[state] + (symbol,)
                queue.append(dest)
    seen = set()
    for depth in count():
        for middle in product(model.alphabet, repeat=depth):
            for prefix in access.values():
                for suffix in suffixes:
                    word = prefix + middle + suffix
                    if word not in seen:
                        seen.add(word)
                        yield word


def _window_words(alphabet, max_length, allowance, *, fill="none", seed=0):
    """Split a de Bruijn cycle into overlapping reset-delimited episodes."""
    if not allowance:
        return
    base = len(alphabet)
    if base == 1:
        yield alphabet * min(allowance, max_length)
        return
    if allowance < base:
        for i in range(0, allowance, max_length):
            yield alphabet[i : min(i + max_length, allowance)]
        return

    # Each graph edge represents one length-order window. Account for the
    # overlap needed after every reset before allocating the graph.
    order, edges = 1, base
    while order < max_length:
        next_edges = edges * base
        stride = max_length - order
        chunks = (next_edges + stride - 1) // stride
        if next_edges + chunks * order > allowance:
            break
        order, edges = order + 1, next_edges
    vertices = edges // base
    next_symbol = [0] * vertices
    stack = [(0, None)]
    reverse_cycle = []
    while stack:
        vertex, incoming = stack[-1]
        symbol = next_symbol[vertex]
        if symbol < base:
            next_symbol[vertex] += 1
            stack.append(((vertex * base + symbol) % vertices, symbol))
        else:
            stack.pop()
            if incoming is not None:
                reverse_cycle.append(alphabet[incoming])
    cycle = tuple(reversed(reverse_cycle))
    linear = cycle + cycle[: order - 1]
    remaining = allowance
    used = {}
    for i in range(0, edges, max_length - order + 1):
        word = linear[i : i + max_length]
        remaining -= len(word)
        if fill == "novel":
            for j in range(len(word) - order):
                used.setdefault(word[j : j + order], set()).add(word[j + order])
        yield word

    if fill == "none" or order == max_length:
        return
    # Keep the schedule reproducible across hypotheses so cached complete
    # episodes can be checked again without spending more target calls.
    rng = np.random.default_rng(seed)
    while remaining > order:
        length = min(max_length, remaining)
        word = [alphabet[i] for i in rng.integers(base, size=length)]
        if fill == "novel":
            for j in range(order, length):
                prefix = tuple(word[j - order : j])
                endings = used.setdefault(prefix, set())
                if len(endings) < base and word[j] in endings:
                    start = int(rng.integers(base))
                    for offset in range(base):
                        symbol = alphabet[(start + offset) % base]
                        if symbol not in endings:
                            word[j] = symbol
                            break
                endings.add(word[j])
        yield tuple(word)
        remaining -= length


def fit_stream_machine(
    episode,
    alphabet,
    *,
    max_queries=10000,
    max_symbols=None,
    max_states=128,
    checks=100,
    systematic_checks=0,
    window_symbols=0,
    window_fill="none",
    check_length=32,
    seed=0,
    log=None,
    statistics=None,
):
    """Probe fresh episodes, refine state partitions using distinguishing suffixes.

    Close a table of access strings against all one-symbol extensions. Random
    and optional systematic challenges supply counterexamples. Challenge counts
    apply per closed hypothesis. Episode and symbol budgets cover the entire fit.
    A passed batch is empirical.
    """
    alphabet = tuple(alphabet)
    if (
        not alphabet
        or len(set(alphabet)) != len(alphabet)
        or any(
            type(v) is not int or v < 1 for v in (max_queries, max_states, check_length)
        )
        or any(
            type(v) is not int or v < 0
            for v in (checks, systematic_checks, window_symbols)
        )
        or window_fill not in ("none", "random", "novel")
        or checks + systematic_checks + window_symbols == 0
        or (
            max_symbols is not None
            and (type(max_symbols) is not int or max_symbols < 1)
        )
    ):
        raise ValueError("invalid alphabet or search bounds")
    cache = {}
    episodes_run = symbols_run = 0
    challenges = {"random": 0, "systematic": 0, "windows": 0}
    counterexamples = []
    suffixes = [(a,) for a in alphabet]
    prefixes = [()]
    rng = np.random.default_rng(seed)

    def finish(model, reason):
        if statistics is not None:
            statistics.update(
                queries=episodes_run,
                symbols=symbols_run,
                challenges=challenges.copy(),
                counterexamples=counterexamples.copy(),
                reason=reason,
                suffixes=len(suffixes),
                access_strings=len(prefixes),
            )
        return model

    class Exhausted(Exception):
        pass

    def query(word):
        nonlocal episodes_run, symbols_run
        if word not in cache:
            if episodes_run >= max_queries:
                raise Exhausted("query budget")
            if max_symbols is not None and symbols_run + len(word) > max_symbols:
                raise Exhausted("symbol budget")
            result = tuple(episode(word))
            episodes_run += 1
            symbols_run += len(word)
            if len(result) != len(word):
                raise ValueError("expected one output per input")
            if log is not None:
                log({"input": word, "output": result})
            for i, y in enumerate(result, 1):
                key = word[:i]
                if key in cache and cache[key] != y:
                    raise ValueError("inconsistent prefix output across resets")
                cache[key] = y
        return cache[word]

    def row(p):
        return tuple(query(p + s) for s in suffixes)

    def refine(groups):
        for group in groups.values():
            for a in alphabet:
                leader = group[0] + (a,)
                left = row(leader)
                if left not in groups:
                    prefixes.append(leader)
                    return True
                for other in group[1:]:
                    right = row(other + (a,))
                    if left != right:
                        idx = next(
                            i for i, (x, y) in enumerate(zip(left, right)) if x != y
                        )
                        suffixes.append((a,) + suffixes[idx])
                        return True
        return False

    try:
        while True:
            groups = {}
            for p in prefixes:
                groups.setdefault(row(p), []).append(p)
            if len(groups) > max_states:
                return finish(None, "state budget")
            if refine(groups):
                continue
            index = {key: i for i, key in enumerate(groups)}
            table = tuple(
                tuple(
                    (index[row(group[0] + (a,))], query(group[0] + (a,)))
                    for a in alphabet
                )
                for group in groups.values()
            )
            model = StreamMachine(alphabet, table)
            random_words = (
                tuple(
                    alphabet[i] for i in rng.integers(len(alphabet), size=check_length)
                )
                for _ in range(checks)
            )
            suite = chain(
                (("random", word) for word in random_words),
                (
                    ("windows", word)
                    for word in _window_words(
                        alphabet,
                        check_length,
                        window_symbols,
                        fill=window_fill,
                        seed=seed,
                    )
                ),
                (
                    ("systematic", word)
                    for word in islice(
                        _systematic_words(model, suffixes), systematic_checks
                    )
                ),
            )
            for kind, word in suite:
                query(word)
                challenges[kind] += 1
                prediction = model.predict(word)
                mismatch = next(
                    (i for i, y in enumerate(prediction, 1) if y != cache[word[:i]]),
                    None,
                )
                if mismatch is not None:
                    counterexamples.append({"kind": kind, "word": word[:mismatch]})
                    known = set(prefixes)
                    prefixes.extend(
                        word[:i]
                        for i in range(1, mismatch + 1)
                        if word[:i] not in known
                    )
                    break
            else:
                return finish(
                    model,
                    "passed bounded challenges"
                    if systematic_checks or window_symbols
                    else "passed random challenges",
                )
    except Exhausted as exc:
        return finish(None, str(exc))


def _scalar(value):
    if isinstance(value, (int, np.integer, bool, np.bool_)):
        return int(value)
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        converted = float(value)
        if np.isfinite(converted) and converted == value:
            return converted
    raise ValueError("expected a finite scalar numerical symbol")


def _freeze_vector(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        if isinstance(value, np.ndarray) and value.ndim != 1:
            raise ValueError("expected a one-dimensional numerical vector")
        return tuple(value)
    return value


def _numerical_value(value):
    value = _freeze_vector(value)
    if isinstance(value, tuple):
        if not value:
            raise ValueError("expected a nonempty vector")
        return tuple(map(_scalar, value))
    return _scalar(value)


def _shape(value):
    return [len(value)] if isinstance(value, tuple) else []


def recover_discrete_callable(
    function,
    alphabet,
    *,
    reset,
    output,
    seed=0,
    max_queries=10000,
    max_symbols=None,
    max_states=128,
    checks=100,
    check_length=32,
    systematic_checks=0,
    window_symbols=0,
    window_fill="none",
):
    """Learn a Mealy machine from scalar or fixed-width joint observations and a deterministic reset callback.

    Save an inspectable transition table, query transcript and budget outcome.
    On exhaustion return None and retain the evidence collected so far.
    """
    alphabet = tuple(map(_numerical_value, alphabet))
    if not alphabet or len(set(alphabet)) != len(alphabet):
        raise ValueError("expected a nonempty alphabet of distinct inputs")
    input_shape = _shape(alphabet[0])
    if any(_shape(s) != input_shape for s in alphabet):
        raise ValueError("all alphabet entries must have the same input shape")
    output_shape = None
    options = {
        "seed": seed,
        "max_queries": max_queries,
        "max_symbols": max_symbols,
        "max_states": max_states,
        "checks": checks,
        "check_length": check_length,
        "systematic_checks": systematic_checks,
        "window_symbols": window_symbols,
        "window_fill": window_fill,
    }
    path = Path(output)
    path.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema": 2,
        "input_shape": input_shape,
        "output_shape": output_shape,
        "kind": "discrete_stream",
        "alphabet": alphabet,
        "config": options,
    }
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    stats = {}
    with (path / "queries.jsonl").open("w", buffering=1) as stream:

        def record(row):
            print(json.dumps(row, allow_nan=False), file=stream)

        def episode(word):
            nonlocal output_shape
            result = []
            try:
                reset()
                for symbol in word:
                    raw = function(*symbol) if input_shape else function(symbol)
                    value = _numerical_value(raw)
                    shape = _shape(value)
                    if output_shape is None:
                        output_shape = shape
                    elif shape != output_shape:
                        raise ValueError("callable output shape changed")
                    result.append(value)
            except Exception as exc:
                record({"input": word, "output": result, "error": repr(exc)})
                raise
            return result

        model = fit_stream_machine(
            episode, alphabet, statistics=stats, log=record, **options
        )
    (path / "statistics.json").write_text(json.dumps(stats, indent=2) + "\n")
    manifest["output_shape"] = output_shape
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if model is not None:
        (path / "stream.json").write_text(json.dumps(model.pack(), indent=2) + "\n")
    return model
