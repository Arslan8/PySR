# Reuse a fitted equation as a Julia component

A component packages the scalar equation selected by `PySRRegressor.get_best()` and the definitions it calls. Python controls fitting, retention and task selection. Julia executes the program. The same artifact can be called directly or supplied to a fresh PySR search.

```python
from pysr import PySRRegressor
from pysr.components import LearnedComponent, RecoverySession

session = RecoverySession.open_or_create(
    session_directory, target_id=binary_sha256, metadata={"architecture": arch}
)
run = session.begin_run(config={"task_set": "regions"}, seed=17)
donor = PySRRegressor(random_state=17, precision=32).fit(X, y)
program = donor.export_component(name="region_17")  # or index=2
session.add(program, run_id=run, task_id="region_17", data_fingerprint=data_sha256)
program.save("region_17")
values = program.evaluate_julia(X_next)  # samples by ordered input columns
```

In a later process, reopen the directory with the same target ID and start a new run. Select IDs from the session snapshot or filter by precision and arity. Supply only the roots you want offered as search operators.

```python
session = RecoverySession.open_or_create(session_directory, target_id=binary_sha256)
run = session.begin_run(config={"task_set": "callers"})
programs = session.select_components(precision=32, arity=2)
recipient = PySRRegressor(operators={2: ["+"]}, precision=32)
recipient.fit(X_next, y_next, components=programs)
session.add(recipient.export_component("caller"), run_id=run, task_id="caller")
```

For a runnable two-process example, run these commands from the repository root.

```sh
python examples/component_session.py /tmp/component-session donor
python examples/component_session.py /tmp/component-session recipient
```

Each process fits only its own task. The script reports the equation, held-out error, artifact read time, first Julia batch including compilation, and mean time over 20 warm calls including NumPy/Julia transfers. Julia is already running for the fit. These times exclude starting Python and the Julia runtime.

## Contract and execution

* `component.json` is authoritative. Schema 1 defines a stateless scalar-to-scalar program with 1–255 ordered scalar arguments and one scalar result. Every argument and the result use the definition's precision (32 or 64 bits). The public arity includes unused inputs. Each definition's `bindings` lists referenced zero-based slots. Each individual call site lists its argument expressions in order. A constant model retains its full input signature and can be used as a constant-valued operator.
* `definitions` contains the entry and exactly its transitive closure. The SHA-256 ID covers the validated body, dependency identities, precision, arity and binding information. Display aliases, input names, session IDs and fit statistics can vary independently. Numeric leaves carry IEEE bits in hexadecimal. Nodes are arrays beginning with `arg`, `bits`, `op` or `call`. Provenance includes the exporting versions, run ID, selected row, available loss, score and complexity. Unavailable evaluation counts are null. Caller-created compositions can have empty fit provenance.
* `component.jl` contains ordinary typed functions in `M_<entry ID>`. Load it with Julia Base alone using `m = include("region_17/component.jl")`, then call `m.entry(a, b)` or `m.batch(X)` with the declared float type. Each helper is emitted once. Search registers definitions from the same lowering, in dependency order, and installs them on new local multiprocessing workers before search. Dependencies become active search operators only when the caller selects them as roots.
* `LearnedComponent.load(path).evaluate_julia(samples)` evaluates a batch through JuliaCall. A one-dimensional input evaluates one sample. The bridge converts inputs to the declared precision and returns a scalar or a one-dimensional array. The runtime keeps loaded modules, and the adapter caches module lookup. A new process recompiles the functions it needs. Ordinary `model.predict()` retains PySR's symbolic/NumPy path with generated mappings and its usual simplification behavior.
* A caller can compose an explicit call graph without another fit. For example, `LearnedComponent.compose(inputs=["a","b"], precision=32, components=[g], body=["call",g.id,["arg",1],["arg",0]])` exchanges the arguments of a binary component. The resulting program has the same execution, export and import interfaces.
* Imports check schema, identities, signatures, compatibility and closure before installing a vocabulary. The limits are 128 distinct definitions per vocabulary, depth 64 and 8,192 nodes per body or fully substituted expression. Substitution charges repeated argument trees separately. Search uses PySR's ordinary local operator complexity, normally one unit per call plus the argument trees. The stored library is a separate cost. Use `complexity_of_operators` to change a root's search cost. Component import requires a fresh fit.

## Numerical contract

The default real scalar backend tree supplies the operators, argument order and constant bits. The supported binary primitives are Julia `+`, `-`, `*` and `/`. Unary primitives are `abs`, `square` (one multiplication) and backend `sqrt` (negative argument returns typed NaN). Operations use the declared precision in tree order. Finite results retain IEEE rounding and signed zero, including sqrt of negative zero. Division uses ordinary floating-point division with the backend's invalid-result handling. Schema 1 declares finite scalar inputs. The default DynamicExpressions evaluator signals an incomplete evaluation for a nonfinite result and the expression call returns a NaN batch. The generated scalar function returns typed NaN for an invalid subtree; the batch entry propagates failure to the batch. Test against the Julia expression when NumPy simplification changes operation order.

The generated source requests neither fast math nor fused multiply-add. Runtime and backend versions are recorded for reproducibility. Native arithmetic and sqrt were tested on the local CPU; cross-platform NaN payload identity is outside this contract. Unsupported custom functions, alternative expression representations, complex numbers, and turbo/bumper execution raise export errors. An equations CSV alone lacks the backend tree needed for export. Vectors, tensors, history/state, arbitrary Julia source imports and exact evolutionary population resumption are outside schema 1.

## Session ownership

Choose a directory per target, for example under a caller-managed content fingerprint. Paths to input binaries do not participate in identity. BIND owns the opaque target ID, interpretation metadata, task IDs, outcomes and selection policy. The API rejects a different target ID or different supplied metadata when opening an existing directory. Store location-dependent information in run config if it can change.

`begin_run` returns a unique run ID. `add` checkpoints a returned program immediately. Use `record` for reuse or unresolved attempts and `snapshot` to inspect prior runs. Tasks retain artifact references even if another fit later produces the same program ID with different statistics. Each write takes a session lock, publishes complete artifact directories, then atomically replaces the JSON snapshot. An interrupted writer can leave an unreferenced artifact. The last published snapshot remains readable. No training observations or live Julia handles are required to reopen the session.

For explicit exchange between targets, call `destination.import_from(source, [program_id], run_id=destination_run)`. The destination copies self-contained artifacts and records the source target and producing task records. Its run history remains independent and it can execute the programs after the source moves. Importing components into a fit leaves the durable catalogs intact.

## Observed exchange on the master-based implementation

The example ran with PySR 2.7.3, SymbolicRegression.jl 2.7.2 and Julia 1.11.9. Each fit had 25 iterations, four populations of 32, 128 training samples and no guesses. The recipient process reopened the session and selected the donor from disk. The table abbreviates its content-derived identifier as `g`. Errors are maximum absolute differences on 256 fresh samples.

| Task | Selected backend equation | Julia error | Ordinary predict error | Artifact read | First Julia batch | Warm Julia batch |
|---|---|---:|---:|---:|---:|---:|
| Donor | `g(a,b) = (a*a) + (b*b)` | 0 | 0 | 0.59 ms | 123 ms | 34 µs |
| Recipient | `g(x2, x1*x0)` | 0 | 1.91e-6 | 0.71 ms | 132 ms | 34 µs |

The recipient had multiplication and the donor as its search operators. The numerical difference in ordinary prediction is consistent with the existing symbolic export simplifying the expression. The timings are single-machine measurements, including Python-to-Julia bridge overhead. They do not establish a comparative speedup.

The implementation lives in `pysr/components/`. Estimator integration is in `pysr/sr.py` and default symbolic mappings are added in `pysr/expression_specs.py`. The Linux CI invocation runs `python -m pytest -q pysr/test/test_components.py`, including a fresh standalone Julia process, a two-process recovery session and a two-worker search.
