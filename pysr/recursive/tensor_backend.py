"""Compile the validated tensor grammar into a fresh, serial PySR TypeSpec."""

from .backend import RegistrationError, candidate_trees
from .indexed import IndexedOperator

NAMES = {
    "+": "tensor_add",
    "-": "tensor_sub",
    "*": "tensor_mul",
    "/": "tensor_div",
    "abs": "tensor_abs",
    "mean": "tensor_mean",
    "sum": "tensor_sum",
    "rank": "tensor_rank",
    "sqrt": "tensor_sqrt",
}
INVALID = "RDTensor(Float64[])"


def expression_source(tree):
    if tree.kind in ("argument", "variable"):
        return ("a" if tree.kind == "argument" else "x") + str(tree.value)
    args = ", ".join(expression_source(c) for c in tree.children)
    name = NAMES[tree.value] if tree.kind == "primitive" else tree.value
    return f"{name}({args})"


def indexed_source(name, op, limit):
    """Emit scalar loops from index assignments. No named tensor kernels."""
    layout = op.layout
    slots = "ijk"
    lines = [f"function {name}(a0, a1)"]
    extents = {}
    accesses = []
    for arg, axes in enumerate(layout.operands):
        data = f"a{arg}.data"
        lines.append(
            f"ndims({data}) == {len(axes)} && !isempty({data}) || return {INVALID}"
        )
        for dim, axis in enumerate(axes, 1):
            length = f"size({data},{dim})"
            if axis in extents:
                lines.append(f"{extents[axis]} == {length} || return {INVALID}")
            else:
                extents[axis] = length
        accesses.append(data + "[" + ",".join(slots[i] for i in axes) + "]")
    for i in range(len(extents)):
        lines.append(f"n{i} = {extents[i]}")
    # Overflow-safe iteration-space bound before allocating any result.
    lines.append(f"remaining = {limit}")
    for i in range(len(extents)):
        lines.extend(
            [
                f"n{i} <= remaining || return {INVALID}",
                f"remaining = div(remaining, n{i})",
            ]
        )
    shape = ", ".join(f"n{i}" for i in range(layout.output_rank))
    lines.append(f"out = Array{{Float64}}(undef, {shape})")
    for i in range(layout.output_rank):
        lines.append(f"for {slots[i]} in 1:n{i}")
    if op.reverse:
        accesses.reverse()
    term = f"({accesses[0]} {op.primitive} {accesses[1]})"
    if op.reducer:
        reduction = {
            "sum": "sum",
            "product": "prod",
            "min": "minimum",
            "max": "maximum",
        }[op.reducer]
        k = layout.output_rank
        term = f"{reduction}((let v = {term}; isfinite(v) ? v : NaN end) for {slots[k]} in 1:n{k})"
    lines.append("out[" + ",".join(slots[: layout.output_rank]) + f"] = {term}")
    lines.extend(["end"] * layout.output_rank)
    lines.extend([f"return all(isfinite,out) ? RDTensor(out) : {INVALID}", "end"])
    return "\n".join(lines)


def grammar(primitives, active, library, limit):
    sources, ids = {}, {}
    broadcast = bool(set(primitives.get(1, [])) & {"mean", "sum"})
    for arity, labels in primitives.items():
        ids[arity] = list(labels)
        sources[arity] = []
        for label in labels:
            name = NAMES[label]
            if arity == 1:
                body = {
                    "abs": "RDTensor(abs.(a.data))",
                    "rank": """let v = vec(a.data), order = sortperm(v), ranks = zeros(length(v))
                        i = 1
                        while i <= length(v)
                            j = i
                            while j < length(v) && v[order[j+1]] == v[order[i]]
                                j += 1
                            end
                            ranks[order[i:j]] .= (i+j)/2
                            i = j+1
                        end
                        RDTensor(reshape(ranks, size(a.data)))
                    end""",
                    "sum": "RDTensor([sum(a.data)])",
                    "mean": "RDTensor([sum(a.data)/length(a.data)])",
                    "sqrt": f"all(x -> x >= 0, a.data) ? RDTensor(sqrt.(a.data)) : {INVALID}",
                }[label]
                args = "a"
            else:
                args = "a,b"
                compatible = "size(a.data) == size(b.data)"
                if broadcast:
                    compatible = (
                        f"({compatible} || length(a.data)==1 || length(b.data)==1)"
                    )
                body = f"{compatible} ? RDTensor(a.data .{label} b.data) : {INVALID}"
            empty = (
                "isempty(a.data)"
                if arity == 1
                else "(isempty(a.data) || isempty(b.data))"
            )
            sources[arity].append(
                f"{name}({args}) = (let r = {empty} ? {INVALID} : ({body}); all(isfinite, r.data) ? r : {INVALID} end)"
            )
    for name in active:
        d = library[name]
        if d.body.kind == "indexed":
            source = indexed_source(name, IndexedOperator.decode(d.body.value), limit)
        else:
            args = ", ".join(f"a{i}" for i in range(d.arity))
            source = f"{name}({args}) = {expression_source(d.body)}"
        sources.setdefault(d.arity, []).append(source)
        ids.setdefault(d.arity, []).append(name)
    return sources, ids


def estimator(sources, **kwargs):
    from pysr import PySRRegressor, TypeSpec

    spec = TypeSpec(
        "RDTensor",
        fields={"data": "Union{Matrix{Float64},Vector{Float64}}"},
        sample="rng -> RDTensor(ones(1,1))",
        mutate="(rng, value, temperature) -> value",
        is_valid="v -> !isempty(v.data) && all(isfinite, v.data)",
        init_invalid=f"() -> {INVALID}",
    )
    return PySRRegressor(
        type_spec=spec,
        operators=sources,
        elementwise_loss="""tensor_loss(a,b)::Float64 =
                            size(a.data) == size(b.data) && !isempty(a.data) ?
                            sum(abs2, a.data .- b.data)/length(a.data) : Inf""",
        parallelism="serial",
        deterministic=True,
        warm_start=False,
        populations=3,
        population_size=24,
        ncycles_per_iteration=35,
        tournament_selection_n=8,
        should_optimize_constants=False,
        should_simplify=False,
        complexity_of_constants=kwargs["maxsize"] + 1,
        progress=False,
        verbosity=0,
        temp_equation_file=True,
        **kwargs,
    )


def preflight(primitives, active, library, limit, maxsize):
    from juliacall import JuliaError

    sources, _ = grammar(primitives, active, library, limit)
    model = estimator(sources, maxsize=maxsize)
    try:
        return model._load_type_spec_runtime(for_fit=True, operators=sources)
    except JuliaError as exc:
        raise RegistrationError(str(exc)) from exc
    except ValueError as exc:
        if isinstance(exc.__cause__, JuliaError):
            raise RegistrationError(str(exc)) from exc
        raise


def search(
    X,
    y,
    *,
    primitives,
    active,
    library,
    guesses,
    iterations,
    seed,
    precision,
    maxsize,
    statistics,
    limit,
):
    from .logger import EvaluationCounter

    counter = EvaluationCounter()
    sources, ids = grammar(primitives, active, library, limit)
    model = estimator(
        sources,
        maxsize=maxsize,
        niterations=iterations,
        random_state=seed,
        guesses=guesses or None,
        logger_spec=counter,
    )
    model.fit(X, y)
    statistics["evaluations"] = counter.evaluations
    yield from candidate_trees(model, ids, lambda _: None, primitives=NAMES)
