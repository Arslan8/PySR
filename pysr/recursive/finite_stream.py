"""Active finite-alphabet identification of deterministic resettable streams."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StreamMachine:
    alphabet: tuple
    transitions: tuple  # state zero is initial; cells hold (next state, output)

    def predict(self, word):
        symbols = {s: i for i, s in enumerate(self.alphabet)}
        state = 0
        result = []
        for s in word:
            state, y = self.transitions[state][symbols[s]]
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
            tuple(data["alphabet"]),
            tuple(tuple(tuple(cell) for cell in row) for row in data["transitions"]),
        )


def fit_stream_machine(
    episode,
    alphabet,
    *,
    max_queries=10000,
    max_states=128,
    checks=100,
    check_length=32,
    seed=0,
    log=None,
    statistics=None,
):
    """Probe fresh episodes, refine state partitions using distinguishing suffixes.

    Close a table of access strings against all one-symbol extensions. Random
    conformance challenges supply counterexamples. A passed batch is empirical.
    """
    alphabet = tuple(alphabet)
    if (
        not alphabet
        or len(set(alphabet)) != len(alphabet)
        or any(
            type(v) is not int or v < 1
            for v in (max_queries, max_states, checks, check_length)
        )
    ):
        raise ValueError("invalid alphabet or search bounds")
    cache = {}
    count = 0
    suffixes = [(a,) for a in alphabet]
    prefixes = [()]
    rng = np.random.default_rng(seed)

    def finish(model, reason):
        if statistics is not None:
            statistics.update(
                queries=count,
                reason=reason,
                suffixes=len(suffixes),
                access_strings=len(prefixes),
            )
        return model

    class Exhausted(Exception):
        pass

    def query(word):
        nonlocal count
        if word not in cache:
            if count >= max_queries:
                raise Exhausted
            result = tuple(episode(word))
            count += 1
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
            for _ in range(checks):
                word = tuple(
                    alphabet[i] for i in rng.integers(len(alphabet), size=check_length)
                )
                query(word)
                prediction = model.predict(word)
                mismatch = next(
                    (i for i, y in enumerate(prediction, 1) if y != cache[word[:i]]),
                    None,
                )
                if mismatch is not None:
                    known = set(prefixes)
                    prefixes.extend(
                        word[:i]
                        for i in range(1, mismatch + 1)
                        if word[:i] not in known
                    )
                    break
            else:
                return finish(model, "passed random challenges")
    except Exhausted:
        return finish(None, "query budget")
