"""Serial staged adapter for PySR 2.7.3 / SymbolicRegression.jl 2.7.2."""

from functools import partial

from pysr.expression_specs import ExpressionSpec

from .expressions import INFIX, PRIMITIVES, Node, constant, interpret, render


class TreeExportSpec(ExpressionSpec):
    """The external archive consumes trees. Defer expansion until its bound is checked."""

    def create_exports(self, model, equations, search_output, i=None):
        return equations.iloc[:, :0]


class RegistrationError(ValueError):
    pass


def _install_where_positive():
    from pysr import jl

    jl.seval(
        "where_positive(test, yes, no) = (isfinite(test) && isfinite(yes) && isfinite(no)) "
        "? ifelse(test > zero(test), yes, no) : oftype(test, NaN)"
    )


def _install_atan2():
    from pysr import jl

    jl.seval(
        "atan2(y, x) = (isfinite(y) && isfinite(x) && !(iszero(y) && iszero(x))) ? atan(y, x) : oftype(y, NaN)"
    )


def _symbolic_where_positive(test, yes, no):
    import sympy

    return sympy.Piecewise((yes, test > 0), (no, True))


def symbolic(d, library, *args):
    import sympy

    def apply(op, values):
        if op == "where_positive":
            return _symbolic_where_positive(*values)
        if op == "atan2":
            return sympy.atan2(*values)
        return PRIMITIVES[op][1](*values)

    return interpret(
        d.body,
        library,
        None,
        sympy.Float,
        apply,
        args,
    )


def register(d):
    from juliacall import JuliaError

    from pysr import jl

    args = [f"a{i}" for i in range(d.arity)]

    def code(n):
        if not n.children:
            return render(n, julia=True)
        values = [code(c) for c in n.children]
        if n.kind == "learned" or n.value not in INFIX:
            expr = f"{n.value}({', '.join(values)})"
        else:
            expr = f"({values[0]} {n.value} {values[1]})"
        # An invalid intermediate stays invalid even inside a learned operation.
        return f"(let v = {expr}; isfinite(v) ? v : oftype(v, NaN) end)"

    source = f"{d.name}({', '.join(args)}) = {code(d.body)}"
    try:
        if any(n.value == "where_positive" for n in d.body.walk()):
            _install_where_positive()
        if any(n.value == "atan2" for n in d.body.walk()):
            _install_atan2()
        jl.seval(source)
        probe = ", ".join([f"Float{d.precision}(1)"] * d.arity)
        if not jl.seval(f"{d.name}({probe}) isa Float{d.precision}"):
            raise RegistrationError("unexpected Julia return type")
    except JuliaError as exc:
        raise RegistrationError(str(exc)) from exc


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
):
    from pysr import PySRRegressor

    from .logger import EvaluationCounter

    counter = EvaluationCounter()
    operators = {k: list(v) for k, v in primitives.items()}
    for k in active:
        operators.setdefault(library[k].arity, []).append(k)
    mappings = {k: partial(symbolic, library[k], library) for k in active}
    if "where_positive" in operators.get(3, []):
        _install_where_positive()
        mappings["where_positive"] = _symbolic_where_positive
    if "atan2" in operators.get(2, []):
        import sympy

        _install_atan2()
        mappings["atan2"] = sympy.atan2
    model = PySRRegressor(
        operators=operators,
        expression_spec=TreeExportSpec(),
        guesses=guesses or None,
        extra_sympy_mappings=mappings,
        logger_spec=counter,
        niterations=iterations,
        populations=4,
        population_size=32,
        ncycles_per_iteration=80,
        maxsize=maxsize,
        precision=precision,
        random_state=seed,
        parallelism="serial",
        deterministic=True,
        warm_start=False,
        progress=False,
        verbosity=0,
        temp_equation_file=True,
    )
    model.fit(X, y)
    statistics["evaluations"] = counter.evaluations
    yield from candidate_trees(
        model, operators, lambda value: constant(value, precision)
    )


def candidate_trees(model, operators, constant_leaf, primitives=PRIMITIVES):
    """Copy the front and final populations before discarding the Julia enumeration."""
    from pysr import jl

    DE = jl.SymbolicRegression.InterfaceDynamicExpressionsModule.DE

    def convert(n):
        degree = int(n.degree)
        if not degree:
            if n.constant:
                return constant_leaf(n.val)
            return Node("variable", int(n.feature) - 1)
        op = operators[degree][int(n.op) - 1]
        children = tuple(convert(DE.get_child(n, i + 1)) for i in range(degree))
        if None in children:
            return None
        return Node("primitive" if op in primitives else "learned", op, children)

    populations, hof = model.julia_state_
    for complexity in model.equations_.complexity:
        tree = convert(DE.get_tree(hof.members[int(complexity) - 1].tree))
        if tree is not None:
            yield tree, "front"
    for population in populations[0]:
        for member in population.members:
            if member.loss < float("inf"):
                tree = convert(DE.get_tree(member.tree))
                if tree is not None:
                    yield tree, "population"
