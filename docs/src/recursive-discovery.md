# Discovering reusable scalar operators

`pysr.recursive.RecursivePySRRegressor` takes numerical observations of one scalar output. A fresh PySR search evolves trees using primitives and any operators discovered in earlier rounds. Each learned operator takes expression arguments. For instance, a unary operator discovered on a feature can subsequently take a product, a constant, or another learned call as its argument.

## Design strategy

The deliverable is an executable equation and the library needed to evaluate it. Show both the equation with named calls and its expansion into primitives so the reader can inspect what each call contributes.

1. Search on training observations within a shared budget. Mine repeated subtrees in the candidate archive and abstract feature leaves into formal slots, preserving repeated arguments and argument order.
2. Give each definition an immutable identity. A later search can call it on newly constructed arguments, and a later definition can call it. Keep the dependency graph acyclic and the primitives available throughout.
3. Start a fresh search when the vocabulary changes. Carry compatible expressions forward as seeds and retain the external archive. Record calls returned by later searches so readers can distinguish search reuse from a display-only rewrite.
4. Select complete models on separate validation observations. Charge the expression and each transitively used definition once. Report compressed size, model-plus-library cost and expanded complexity. Freeze the model before held-out evaluation.
5. Evaluate hierarchy with the same inputs and total search budget for ordinary PySR, staged primitive search, one-level discovery and recursive discovery. Publish primitive and learned-call equations side by side, including runs where both searches select the same expression.

For executable workloads, the evaluator owns input generation, reset and instrumentation. Test stateful models on whole unseen episodes and let each model advance its own state. Report source-guided composition separately from operators invented and reused by search. Optional hints may order proposals. Each workload must also support a run with hints disabled.

## Workload independence

The installed `pysr.recursive` package takes numerical observations or a
callable with an input contract. Keep reference implementations, native
bindings, source-specific scheduling, target formulas and previous benchmark
checkpoints in external evaluators. Source-assisted comparisons should be
reported separately from discovery using only observed outputs.

For a scalar callable, `recover_callable` accepts one bound per argument.
Omit `source` to probe an opaque function, including a builtin or native
binding. Supplying a source path records its digest for provenance. A
guide for indexed search changes candidate order. Omitting it runs the
same grammar. A compatible transferred vector definition may be tried
alongside automatically proposed components, within the active library
budget. An incompatible definition gets a recorded rejection. Selection
still uses complete-model performance and complexity.

Uniform calls almost surely miss exact equality between two continuous
inputs. With `boundary_probes=True`, the first call in each group of eight
tries zero for one randomly chosen input. The second tries an equal value
for two randomly chosen inputs, sampled from the intersection of their
bounds. If the intervention falls outside the input contract, the original
uniform draw is used. Each split starts its own schedule. Applied probes
are labeled in the query log and count toward the same call budget.
This option changes the training and selection distributions. The default
uses independent uniform inputs.

For a stateful scalar-output function, pass a reset callback and one bound
per positional input. The history fitter compares affine rules over past
and current inputs with affine rules that also use past predicted outputs.
It selects the order and family by rolling out independent selection
episodes. Set `feedback=False` to restrict this search to inputs. To replay
a saved episode model, call `pysr.recursive.history.load_history(path)`
with the saved `history.json`, then call `model.predict(X_episode)` with
one row per time step and one column per input in argument order. Each
prediction starts from reset.

For a nonlinear transition, pass a symbolic history estimator to the same
query interface. The following call assumes a two-input function and a
callback that resets it to a repeatable state.

```python
from pysr.recursive import RecursiveHistoryPySRRegressor
from pysr.recursive.callable import recover_callable

model = recover_callable(
    step, [(-1, 1), (-0.8, 0.8)], reset=reset, output="transition-run",
    estimator=RecursiveHistoryPySRRegressor(rounds=3, total_search_budget=24),
)
frozen = RecursiveHistoryPySRRegressor.load("transition-run")
predicted_episode = frozen.predict([[0.2, -0.1], [0.5, 0.6]])
print(frozen.format_model())
```

The symbolic history estimator defaults to current inputs and the previous
scalar output. Set `input_lags` and `feedback_lags` to widen the search
window. For example, bounds of three expose all input coordinates from
the current and three previous calls plus the last three scalar outputs.
The search chooses which coordinates to use. Set `feedback_lags=0` for
an input-only symbolic search. Both counts are measured in calls.

Training rows concatenate input vectors from newest to oldest, followed by
observed outputs from newest to oldest, starting one step back. Missing
history at reset is zero. The outer model score and operator decisions
use complete selection episodes rolled forward using predicted outputs.
Each call to `predict` starts a new episode. `format_model()` labels each
lagged coordinate used by the selected expression. This representation
covers behavior expressible within the configured history window. The
affine estimator separately searches orders up to its `max_order` setting.

The synthetic portability benchmark supplies no source, workload checkpoints,
target labels or fitted operator library to the learner. It checks an
installed wheel on a live scalar function and on generated indexed
functions with absent and misleading guides. See the reproduction commands
in `benchmarks/synthetic/README.md`.


## Recovering a discrete stream with hidden state

For a deterministic, resettable numerical callable with a **known finite input
alphabet**, the finite-state backend can infer a transition table from repeated
calls. Histories whose future outputs differ occupy different inferred states.
The state numbers describe observable behavior. The target's state variables,
number of states and transition table are private.

```python
from pysr.recursive.finite_stream import StreamMachine, recover_discrete_callable

machine = recover_discrete_callable(
    step, (0, 1, 2), reset=reset, output="stream-run",
    checks=20, check_length=32, window_symbols=6600,
    max_queries=3500, max_symbols=25000,
)
if machine is not None:
    frozen = StreamMachine.load("stream-run")
    print(frozen.format_model())
    print(frozen.predict([1, 2, 0, 2]))
```

Every episode starts at reset. Each transition table cell stores the next
state and the output emitted on that input. The run directory records the
alphabet, search settings, input/output episodes, discovered counterexamples,
actual symbol and episode costs, and a table on successful completion.
The scalar symbolic and discrete table backends have separate model classes.

For a multi-argument callable, pass the allowed input tuples as alphabet
entries. For example, `[(0, 0), (0, 1), (1, 0), (1, 1)]` invokes
`step(a, b)` with exactly those argument pairs. A fixed-width tuple, list,
or one-dimensional array returned by the callable is copied into an
immutable tuple before the next call. The full output participates in
state discovery. All inputs have the same arity and all outputs have the
same shape throughout a fit. Version-two manifests record both shapes.
Version-one scalar runs remain loadable.

For a vector-output table, `frozen.factor_outputs()` computes the smallest
state partition preserving each channel's future outputs. It groups channels
that induce the same partition. The grouped model competes with a single
minimized joint table. The size comparison counts one destination and
each returned scalar per table cell, plus a channel index per split output.
The smaller representation can be inspected with `format_model()` and
replayed with `predict(word)`. Predictions reassemble outputs in their
original order. This is a post-fit operation on the saved transition table
and consumes no additional target calls. The channel projections use standard
[Mealy state minimization](https://web.iitd.ac.in/~debanjan/ELL_318_Lecture8_StateMinimization_DBRevised.pdf).

A closed hypothesis can be challenged with random episodes (`checks` of
length `check_length`), systematic words (`systematic_checks`), or overlapping
chunks of a de Bruijn cycle (`window_symbols`). These allowances apply per
hypothesis. The systematic tests extend a shortest route to each reachable
state and append suffixes that separate observed behaviors. The cycle schedule
chooses the largest complete window order that fits its symbol allowance and
maximum episode length. Chunk overlap preserves window coverage at resets.
By default, `window_fill="none"` stops when the cycle is complete. With
`window_fill="random"`, the remaining allowance funds random episodes.
With `window_fill="novel"`, the scheduler favors a symbol that has not yet
followed the current window within any episode of this suite. It samples
randomly when all continuations have been seen. Both fill modes respect the
episode length limit and stop when the remaining allowance cannot cover
a longer window. Rechecking a hypothesis with the same seed reproduces the
schedule so the learner can reuse cached episodes.

Passing a bounded suite is empirical. Independent model verification requires
other evidence, such as an exhaustive comparison with an external reference.
The construction uses established techniques from finite-state conformance
testing and sequence coverage. [Conformance testing](https://link.springer.com/chapter/10.1007/978-3-031-57249-4_6) · [De Bruijn sequences](https://debruijnsequence.org/)

`max_queries` limits actual reset-delimited episodes across the fit.
`max_symbols` optionally limits the total individual calls across those
episodes. Cached prefixes consume neither budget. An episode that would
exceed either budget is skipped and the run records exhaustion. Enumerating
all input histories scales exponentially in history length. Probe schedules
can miss responses that depend on deeper history or a particular reset
context.

For a source-available reference with a complete state representation, a
separate verification step can establish numerical equivalence from reset
over the frozen model's alphabet.

```python
verdict = frozen.verify(reference_reset_state, reference_transition, max_pairs=100_000)
```

The caller supplies an immutable hashable reset state and a deterministic
function `reference_transition(state, symbol) -> (next_state, output)`.
State equality must preserve all distinctions that can affect future
outputs. The checker explores reachable pairs of reference and model
states. It returns `equivalent` after exhausting the reachable graph,
`counterexample` with a shortest input sequence on an output mismatch, or
`inconclusive` when the pair limit prevents closure. The learner never
receives the reference transition or verification result during fitting.

## Run a search

Install this checkout with `python -m pip install -e .`. From the repository root, run `python examples/recursive_discovery.py` for a complete single-task experiment. The example writes the registry, trial history, and selected models to `run_directory/model.json`.

```python
from pysr.recursive import RecursivePySRRegressor

model = RecursivePySRRegressor(
    base_operators={2: ["+", "-", "*", "/"]},
    rounds=5, total_search_budget=60, random_state=0,
    max_learned_operators=6, max_operator_arity=4, max_operator_depth=3,
)
model.fit(X_train, y_train, validation_data=(X_val, y_val))
predictions = model.predict(X_test)
print(model)  # Function definitions followed by the selected equation
print(model.export_model(expand_operators=True))
model.save("run_directory")
restored = RecursivePySRRegressor.load("run_directory")
```

Training and selection require finite arrays of shapes `(n, p)` and `(n,)`. Omitting validation data reserves a reproducible random fifth of the rows (at least one). Only the training rows enter Julia's search and constant optimizer. Validation outputs influence many decisions during fitting. Supply a separate untouched test set for an independent performance measurement.

`model.format_model()` returns the same text as `print(model)`. It gives the selected model’s learned functions short local names in dependency order. The registry and `export_model()` expose their stable IDs.

## Naming the learned functions locally

Install the optional dependency with `python -m pip install -e ".[local-naming]"` and supply a local chat-model GGUF file. The naming step runs after fitting and receives only the function equations. The same namer instance can format multiple models.

```python
from pysr.recursive.naming import GGUFOperatorNamer

namer = GGUFOperatorNamer("/path/to/instruct-model.gguf")
print(model.format_model(name_operator=namer))
```

On the saved nested example (seed 1), Qwen2.5-Coder-0.5B-Instruct Q4_K_M returned `square` for `a0 * a0` using llama-cpp-python 0.3.38 on CPU. The prompt contained the function body with its generic name. Suggested labels are descriptive guesses. The definition stays visible, and an invalid, reserved, or duplicate suggestion keeps its numbered alias. A custom callable may also take `(definition, earlier_definitions)` and return a name or `None`. [Model weights](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF)

| Numbered output | Local LLM output |
| --- | --- |
| `f1(a0) = a0 * a0` | `square(a0) = a0 * a0` |
| `y = f1(f1(x0 + f1(x0)) + f1(f1(x1) + x1))` | `y = square(square(x0 + square(x0)) + square(square(x1) + x1))` |

## What the miner sees

The adapter reads the Pareto front and final population members directly from Julia trees. Each tree is copied into immutable Python nodes, translating transient operator indices **before** changing the grammar. The miner sees finite complete models from the current and earlier rounds. The archive deduplicates exact structure and always keeps the best outer score seen. Its other slots favor different compressed sizes and root operators, then quality. The default capacity is 40.

The miner traverses subtrees of 3–12 nodes. It turns the first distinct feature into slot 0, the second into slot 1, and preserves subsequent references to either slot. It preserves operand order, exact typed literals, and learned call identities. It groups by structural equality without commutation, algebraic normalization, or approximate numerical matching. Equal-size matches of one body in a tree are disjoint. Its support estimate is the larger of the number of distinct bindings and the largest count in any one model. Related variants in a population can therefore supply examples without accumulating one independent vote per variant.

When the scalar grammar includes `where_positive`, an optional seed search
can combine tests and branches from earlier rounds. Set
`conditional_seed_pool=96` to evaluate up to 96 fragments per subsequent
round. The default of zero disables this step. Fragments come from archived
trees. Up to half the pool can contain single unary or binary applications
of configured primitives to feature leaves encountered in those trees.
Set `conditional_seed_mutations=False` to use archived fragments alone.

The seeder uses up to 512 training rows. For each candidate test, it finds
the lowest squared-error branch on each side of zero. Each side must
contain training observations, and every selected fragment must evaluate
to finite values over the sampled rows. Complexity and expanded-size
bounds apply to the combined tree. Up to four trees ranked by normalized
training error plus the model-and-library penalty enter the next round as
guesses. A guess enters the archive only if the backend returns it and it
passes normal complete-model selection. The round log records source model
IDs, fragment and partition counts, training errors and elapsed time.
The optional `conditional_branch_trials` budget allows larger candidate
branches. Each trial applies a configured unary primitive to a non-leaf
fragment, or a binary primitive to that fragment and an archived feature
in either argument order. Each new branch can compete on both sides of
every candidate test. The original best branch pair for each test also
competes under the complete expression's size and complexity limits.
The default of zero keeps the original fragment vocabulary. With a
fragment pool of size P and up to B extra branch evaluations, scoring
requires at most O(P × (P + B)) comparisons per sampled training row.
The round log records B's actual consumption separately from backend
search evaluations. With `conditional_predicate_trials=K`, up to K of the
finite trial branch expressions can also supply the condition. This reuses
their computed values and permits tests involving composed expressions. The
corresponding comparison bound per sampled row is
O((P + min(K, B)) × (P + B)). K defaults to zero.

A proposal must save expression tokens at a call site. Its ranking uses estimated savings times support, less the definition charge, followed by support, best source loss and a capped count of different source expressions. Up to `max_proposals` ranked proposals enter the history per round. One exploration slot can admit the highest eligible proposal even with negative estimated net savings. This gives a new grammar one trial before the operator has paid for itself. Both strict compression screening and bounded exploration can miss abstractions that become valuable only later.

Before registration, the driver compresses a complete source model and checks identical predictions on selection inputs. Registration also checks the Julia function and return type. A failed check records its reason and leaves the prior archive available. Promotion requires a complete searched model using the definition or a descendant to win under the outer score. Unused operators retire after `grace_rounds` or at the last round. Dependencies of active children stay active. All immutable definitions survive retirement in the saved registry.

## Search and selection costs

`total_search_budget` counts **PySR iterations per fit**, divided across rounds with any remainder assigned to earlier rounds. Each round uses four populations of 32 and 80 cycles per iteration. Trials consume subsequent rounds of this same budget. A Julia logger records the backend's cumulative full-data-equivalent evaluations per round. Equal iteration budgets can consume different evaluation counts and elapsed time. `elapsed_seconds_` measures the whole fit, including JIT compilation in the fit, extraction, mining and registration. Package installation, initial import, saving, and test prediction are outside this timer.

All searches keep the configured primitives. Fresh estimators use serial deterministic search, round-specific seeds and `warm_start=False`. Up to eight archived models supply compatible compressed and expanded guesses subject to `maxsize`. PySR may mutate their arguments, optimize constants, discard them, or find alternatives from scratch. `discovery_history_` distinguishes returned seeds from other searched expressions by exact typed tree identity. A changed constant alone is sufficient to produce a different identity.

The three costs in each `equations_` row are:

| Field | Units and use |
| --- | --- |
| `compressed_size` | Number of expression nodes, including every argument and literal. PySR uses unit node prices for its inner search. |
| `description_length` | Token cost of the selected tree plus each definition in its transitive dependency closure, counted once. A node costs one token. A literal also costs one Float32 payload token or two Float64 payload tokens. A definition costs one header token, one per formal slot, and its body's token cost. A learned call pays one reference token plus its actual arguments. |
| `expanded_size` | Primitive nodes and leaves after exact inlining. Each definition caches overhead and formal-slot multiplicities, so the driver can enforce `max_expanded_size` on actual arguments before expanding a tree. |

Selection minimizes validation MSE divided by validation target variance (scale 1 for a constant target), plus `complexity_penalty * description_length`. The default penalty is 0.001. These are explicit description-length units with fixed-price symbol references, rather than a statistical probability model. The library charge is local to the model under evaluation. The helper `description_length(models, library)` charges shared definitions once for an explicitly specified collection of models.

## Numerical semantics and compatibility

This implementation supports scalar Float32 and Float64, the binary primitives `+`, `-`, `*`, `/`, `atan2(y, x)`, unary `abs`, and the ternary primitive `where_positive(test, yes, no)`. A constant carries its precision and exact hexadecimal floating-point value. Search can fit ordinary constants in call arguments. Constants inside an immutable definition are fixed literals and charged to the definition. Ordinary division retains its singularity. To search piecewise equations, include `3: ["where_positive"]` in `base_operators`. Search constructs the test and both branches as ordinary scalar expressions. Positive tests select the second argument. Negative tests and both signed zeros select the third. Evaluation is eager and requires all three arguments to be finite, including the unused branch. The SymPy mapping expresses the piecewise formula on this finite domain. The outer evaluator propagates a nonfinite intermediate as NaN, rejects invalid complete candidates on either split, and returns NaN for an invalid prediction row.

The same validated body supplies the Julia function, SymPy mapping, numerical evaluator, and structural expansion. The staged adapter defers eager symbolic export. It registers Julia definitions in dependency order and evaluates them in the serial process. The numerical predictions and bounded expanded export come from the saved AST. This scalar driver supports serial search. The tensor driver below shares its registry and selection machinery.

The optional scalar `atan2` returns the signed, quadrant-aware angle in radians and accepts arbitrary scalar expressions for its two arguments. Include `"atan2"` in the binary operators to enable it. A zero vector or a nonfinite argument produces NaN. NumPy and Julia preserve signed zero at the negative horizontal axis. SymPy represents the real-valued angle without distinguishing signed zeros.

This checkout declares PySR 2.7.3 and SymbolicRegression.jl ~2.7.2. The adapter uses arity-keyed `operators`, `guesses`, the default Julia expression representation, `julia_state_` and the backend evaluation logger. Check the recorded versions when porting tree access to another backend. Schema 1 saves JSON for prediction, including split fingerprints, seed schedule, definitions, per-model scores, provenance and lifecycle decisions. Loading validates the schema, bindings, content-derived names and expansion bounds. Backend checkpoint resume is unsupported. The prediction model contains no training rows or dataset-bound feature columns.

`operator_library_` maps stable names to immutable definitions. `provenance_` indexes discovery evidence and current status by the same names. `equations_[0]` is the selected complete model. `discovery_history_` records the round grammar, guesses, returned model IDs, objective winner, proposals and decisions. Use the saved run to audit which calls appeared after a grammar change.

The evidence is predictive. A useful library can differ from the generating formula, and observations of a final output do not identify a unique internal implementation. Corpus-based abstraction and iterative library learning have precedents in [Stitch](https://arxiv.org/abs/2211.16605) and [DreamCoder](https://arxiv.org/abs/2006.08381). Here the corpus comes from symbolic regression searches.

The [benchmark report](../../benchmarks/recursive_results/README.md) includes the observed hierarchy, held-out errors, reproduction commands, and saved search histories.

## Can scalar observations reveal a matrix layout?

Run `python examples/matrix_discovery.py --output matrix-run`. Each observation supplies eight shuffled real-valued features and four scalar output channels. Only the generator knows how to reshape the features into two matrices. Four independent PySR fits use addition and multiplication, with 150 iterations per channel. In the recorded run all four winners were primitive expressions.

A separate recognizer examines the frozen equations. It groups inputs that feed identical sets of outputs, tries row and column assignments, and requires every product term in every output to agree on the same inner-index pairing. If the equations fail that check it reports a null layout. This tests a matrix-product hypothesis after search. The variable-size experiment below learns one rule across shapes and uses that rule inside PySR.

With 320 training pairs, 128 selection pairs and 512 fresh test pairs, the four scalar predictors gave a combined MSE of 7.68e-33. The recovered layout was:

```text
[[y0, y1],    [[x0, x6],    [[x4, x5],
 [y2, y3]] =   [x3, x7]] @   [x1, x2]]
```

Using NumPy matrix multiplication with that layout reproduced all test entries exactly. The observations admit equivalent layouts, including simultaneous permutations of the contracted index. They support a structured interpretation of the features without identifying an original memory layout. [Recorded experiment](../../benchmarks/recursive_results/matrix-2x2.json)

## Learning an indexed rule across sizes

NeuroScope demonstrated inference of supported operator types and attributes from flat operator-level I/O. Its offline stage synthesizes examples with varying shapes and parameters. A classifier proposes a type and dedicated regressors estimate attributes. The earlier 2×2 example on this branch only checked a product layout after scalar search. [Wu et al., USENIX Security 2025, §§5–6](https://www.usenix.org/system/files/usenixsecurity25-wu-ruoyu.pdf)

The experimental `pysr.recursive.indexed.fit_indexed_operator` uses two flat input buffers and one flat target per observation. It assumes known buffer boundaries and consistent row-major storage. Training can contain different buffer lengths. Candidate programs specify index positions for each operand and output, one scalar arithmetic operation, and optionally a reduction. For each candidate, buffer-length constraints determine possible axis extents per observation. The search scores candidates with unique compatible extents by normalized prediction error. Validation selects among the best training candidates. This is a separate bounded enumeration backend. It needs neither a binary nor a pretrained classifier.

Run `python examples/indexed_discovery.py`. In the recorded run the search returned:

```text
Y[i,j] = sum_k(A[i,k] * B[k,j])
```

It received flattened observations from products of sizes (2×3, 3×5) and (3×2, 2×4), and used (4×3, 3×2) for selection. With the rule frozen, its largest error on each of three unseen size triples (3,4,2), (5,7,3), and (1,6,4) was 8.89e-16 or less across four random pairs each. The tests also check recovery of elementwise subtraction and a maximum over differences.

```python
from pysr.recursive.indexed import fit_indexed_operator

op = fit_indexed_operator(training_triples, validation_data=selection_triples)
print(op)
Y = op(A, B)  # Actual array shapes supply the extents at prediction time.
y_flat = op.predict_flat(a_flat, b_flat, output_length=6)
```

Two flat input lengths alone can admit several factorizations. The flat prediction API therefore takes the output length and requires unique extents for the fitted rule. Search supports rank-one or rank-two operands and outputs, direct axis indexing, a single binary operation and at most one reduced axis. The scalar operations are addition, subtraction, multiplication and division. The reductions are sum, product, min and max. This layout grammar assumes known buffer boundaries and row-major order; it covers direct indexing and one optional reduction.

## Registering indexed operators in recursive PySR search

`RecursiveTensorPySRRegressor` fits directly on iterables of `(a_flat, b_flat, y_flat)`. Supply a separate validation iterable. The fitter chooses an indexed proposal, reconstructs rank-one or rank-two values for each observation, and compiles the proposal into a Julia function for PySR’s `TypeSpec`. The expression grammar includes ordinary elementwise primitives as well as the learned function. Every call takes expression arguments. Different observations within a fit may have different extents.

```python
from pysr.recursive import RecursiveTensorPySRRegressor

model = RecursiveTensorPySRRegressor(
    base_operators={2: ["+", "*"]}, rounds=5, total_search_budget=50,
)
model.fit(training_triples, validation_data=selection_triples)
print(model)
prediction = model.predict(A, B)
model.save("tensor-run")
restored = RecursiveTensorPySRRegressor.load("tensor-run")
flat_prediction = restored.predict_flat(a_flat, b_flat, output_length=6)
```

PySR receives the proposed function's direct call as an initial guess. Its populations can change either argument or use other operators. Later rounds mine the actual front and population trees, provisionally register composite definitions, and rebuild a fresh typed search from compatible seeds. Selection charges each transitive definition once. Declining or retiring a function leaves its immutable body available to previously archived models. The fitted JSON records a tensor model kind and supports prediction in a fresh process.

The numeric type is Float64, with two input operands of rank one or two. The primitives `+`, `-`, `*` and `/` act elementwise on equal shapes. The unary primitive `abs` is also available. A shape mismatch or nonfinite evaluation discards the candidate. `max_elements` caps each indexed iteration space before allocating its result. Search excludes tensor-valued constant leaves. The driver runs serially, with three populations of 24 and 35 cycles per iteration.

The initial indexed enumeration records the numbers of training and selection candidates and its elapsed time. `shortlist` limits its selection trials. `total_search_budget` is divided over the subsequent PySR rounds. The outer loss weights observations equally, averaging their per-element MSE and normalizing by their mean target squared magnitude. One indexed body costs one operation token, its input and output axis references, and one token for an optional reduction. The remaining definition and call charges follow the scalar scheme. Expanded node count describes the mathematical program; actual loop work varies with shape.

Run `python examples/recursive_tensor_discovery.py --output tensor-run` for a single-task search. The generator squares the left operand elementwise before multiplying matrices. Only its flat numerical examples enter the fitter. The observed model was:

```text
f1(a0, a1)[i,j] = sum_k(a0[i,k] * a1[k,j])
y = f1(x0 * x0, x1)
```

The indexed trial alone missed the target. PySR found the squared argument in a front candidate whose ID was absent from its round's guesses. Held-out evaluation used three previously unseen size triples and both prediction APIs after reload. [Measured results and frozen registry](../../benchmarks/recursive_results/tensor-composition)

### Soft guidance for identifying an indexed operator

Pass `guide=IndexedSearchGuide({("*", "sum"): 2.0})` and
`exact_tolerance=1e-24` to the tensor estimator's `fit` or to
`fit_indexed_operator`. Import the guide from `pysr.recursive.guide`.
The weight favors all sum-of-products layouts. The search still has to infer
which input and output axes match. Optionally fit the guide offline with
`guide.fit(tasks)`, where each task supplies a (primitive, reducer) label
and examples of (flat A, flat B, flat Y). An Extra Trees classifier uses
lengths, scales, normalized moments and sign frequencies, then averages
family probabilities over training observations. A positive floor and
positive prior weights keep unseen families eligible. Neither validation
nor test observations enter the classifier.

The tolerance is a bound on mean row-normalized squared error on each of
training and validation. The first candidate passing both checks wins, so
ambiguous observations can produce different programs in different orders.
If none passes, search scores every compatible candidate and applies the
ordinary shortlist selection. Omitting the tolerance preserves exhaustive
selection. Guide weights affect order only. Prediction uses the frozen program.

Run `python examples/guided_indexed_discovery.py` to compare four orders
with identical stopping rules. The classifier trains on six labeled vector
reduction families. The independent identification tasks use matrix buffers.
Three seeds gave the following median training candidate counts and identification
times in milliseconds, excluding the one-time 115 ms guide training and imports.

| Target | Ordinary | ML | Prior | ML + prior |
|---|---:|---:|---:|---:|
| Matrix product | 37 / 4.58 | 18 / 4.55 | 2 / 1.45 | 10 / 3.85 |
| Max of differences | 31 / 4.23 | 70 / 9.59 | 38 / 4.59 | 70 / 9.28 |

Each fit used four training and four validation examples. Across four
held-out products per seed at a fresh shape, maximum absolute error was
1.78e-15 for matrix multiplication and zero for max of differences. This
experiment measures the indexed identification stage. The classifier did
not improve on the hand prior for the matrix product.

### Scalar functions of paired vectors

`RecursiveVectorPySRRegressor` accepts examples of two finite, equal-length
vectors and one scalar in a length-one array. Lengths may differ across
examples. Supply a separate validation set to fit. Predictions take two raw
vectors. Save and load use the same inspectable model format as the tensor
estimator. Run `python /path/to/examples/vector_correlation.py` in an empty
output directory to fit, save, reload and evaluate two models.

The optional vector estimator adds whole-vector sum and mean, elementwise
square root and broadcasting of singleton results. A bounded beam search
scores compositions of these primitives on the training outputs. At each
level it combines a vector with a pooled summary of itself using ordinary
arithmetic. Summaries may pool the entries or their squares, optionally
taking a square root. It tries each binary interaction between the two
transformed inputs and each output reduction. Both inputs share a transform
in this proposal stage. PySR can vary each operand independently afterwards.

Beam width (default 8), transformation depth (2), and expression size (48)
bound this additional search. The top complete proposals become first-round
PySR guesses and remain eligible for external model selection. The
`proposal_evaluations` field counts training predictions over the full
dataset per candidate, separately from PySR's iteration and evaluation
counters. End-to-end time includes both stages. Ordinary validation loss
and model-plus-library cost select the exported tree. Search stays serial
and uses Float64. Invalid numerical intermediates invalidate a candidate.

On 96 raw vector pairs with 48 selection pairs, the proposal stage scored
1,464 candidate programs. Four real PySR rounds shared 40 iterations. The
frozen models for seeds 0 and 1 attained RMSEs of 3.03e-16 and 2.90e-16
on 128 new pairs of previously unseen lengths (7 and 16). The earlier
indexed-only experiment returned zero, with RMSE 0.624 on those same pairs.
After separate positive rescalings and offsets, RMSEs were 1.44e-14 and
1.39e-14. The generator uses NumPy correlation to produce target values.
The search receives raw vectors and one observed output per pair.
Neither the operator nor its definition is supplied to the regressor.

The winning expressions are algebraically equivalent to Pearson correlation
for nonconstant inputs. They use identities such as
`sum((a-mean(a))*a) = sum((a-mean(a))²)`. Floating-point cancellation makes
the two sides behave differently at large offsets and very small variance.
These models are evidence of symbolic recovery, not replacements for a
numerically hardened statistics library.

### Using a discovered statistic inside another equation

Run `python examples/vector_operator_consumers.py --output consumer-run`.
The first task observes two vectors and the R² of a one-predictor least-squares
fit with an intercept. Its reference implementation uses fitted residuals.
In this setting R² equals squared Pearson correlation. [SciPy linregress](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.linregress.html)

With `discover_components=True`, the proposal search tries each pooled
expression as a scalar input to a larger program. It scores the identity,
configured scalar unary operations, and binary operations with the same
input in both slots. The highest-ranked component becomes a provisional
two-argument definition. The driver supplies generic composed guesses,
runs real PySR, and charges the definition when selecting a complete model.
The downstream R² values cannot specify the sign convention of a squared
component. The stored body determines which convention this run learned.

The second task takes that frozen definition through
`fit(..., reuse_operator=learned)` and fits new vector pairs labelled with
SciPy's Spearman coefficient. The primitive vocabulary also contains rank
with average ranks for ties. Search tries each unary transform on the
arguments of the transferred call, as well as the ordinary search paths.
Transfer currently accepts closed binary vector definitions with primitive
bodies in the receiving vocabulary.

| Downstream output | Selected equation | Held-out RMSE |
|---|---|---:|
| Least-squares R² | `pearson_corr(x0, x1) * pearson_corr(x0, x1)` | 2.05e-16 |
| Spearman coefficient | `pearson_corr(rank(x0), rank(x1))` | 1.35e-16 |

Both results used 128 held-out pairs of previously unseen lengths. Each
winning AST contains genuine learned calls to the same immutable definition.
The formatter gives the name `pearson_corr` to two exact centered,
normalized-product AST forms after fitting. Other mathematical forms can
retain an anonymous name. The search uses stable operator IDs. No Pearson
reference function or display-name matcher participates in model fitting.

An initial R² run provided only the bare learned call as a seed and missed
the composition (test RMSE 0.360). The reported run also seeds the generic
one-operation compositions explored by the proposal search. Both reported
winning trees were among the generated guesses and returned on the first
PySR Pareto front.

### Recovering continuous vector updates from repeated calls

A resettable function can return a fixed-width finite vector at each call.
For affine dynamics, select the vector history estimator explicitly:

```python
from pysr.recursive import VectorAffineHistoryRegressor
from pysr.recursive.callable import recover_callable

model = recover_callable(
    step, [(-1, 1), (-1, 1)], reset=reset, output="vector-run",
    training=20, selection=8, episode_length=16, seed=0,
    estimator=VectorAffineHistoryRegressor(max_input_lags=1, max_feedback_lags=2),
)
print(model.format_model())
restored = VectorAffineHistoryRegressor.load("vector-run")
predictions = restored.predict(new_episode_inputs)
```

Each row of the input matrix represents one call. Training and selection
counts are in episodes, and lag limits are in calls. The estimator fits an
offset plus weighted current inputs, previous inputs, and previous output
vectors. Inputs and outputs before the start of an episode are set to zero.
For each lag order it fits identifiable least-squares coefficients on training
episodes. Selection replays complete episodes using the model's own previous
outputs. The score averages squared error divided by each selection channel's
variance (divisor one for a constant channel) and adds a configurable penalty
per free scalar coefficient. With coupling enabled, diagonal and dense
feedback compete. Setting `coupled=False` restricts feedback to each channel's
own history. The callable can reuse its output buffer between calls.

This estimator assumes affine matrix operations and searches for their
coefficients, feedback structure and lag orders. Operator invention uses the
separate recursive symbolic backend. A nonlinear update, an unobserved reset
state, or insufficient excitation can prevent accurate recovery.

For vector updates with nonlinear input interactions, set
`max_product_trials` on `VectorAffineHistoryRegressor`. Zero (the default)
runs the original affine search. A positive limit additionally tries one
product of raw input channels per candidate, enumerating unordered pairs
with replacement in feature-index order. With two inputs and a limit of
three, the alternatives are the first input squared, the cross-product,
and the second input squared. For each alternative the ordinary lag search
fits all coefficients, including the lagged effects of that product.
The affine candidate always competes. Selection charges the ordinary
coefficient penalty for every additional free weight and once for the
multiplication. The saved equation identifies both operands explicitly.

This option increases fitting work without querying the target again.
A small trial cap favors early input columns. Each candidate contains at
most one distinct product, and feedback remains linear. This is a bounded
polynomial model family, separate from recursive symbolic operator discovery.

### Challenging a frozen episode model

```python
from pysr.recursive import challenge_callable

report = challenge_callable(
    step, reset=reset, predict=restored.predict, bounds=[(-1, 1)] * 2,
    seed=90300, episodes=12, length=64, atol=1e-10,
)
print(report["status"], report["witness"])
```

Use deterministic targets and a causal predictor that starts from reset on
each episode. The target may return a finite scalar or fixed-width vector.
The predictor receives a time-by-input matrix and returns time-aligned
outputs. Each block of four episodes probes independent uniform inputs,
a constant input, a step between two inputs, and randomly chosen corners.
Choose an unused seed and freeze the model before calling. An audit uses
exactly `episodes * length` target calls. Invalid target observations and
output shape errors raise exceptions. Nonfinite predictions fail the check.

For every output, the required tolerance is `atol + rtol * abs(observed)`.
On a mismatch the report stores the shortest failing prefix observed among
the sampled episodes. Replay it by resetting the function and calling each
row of `witness["inputs"]` in order. The reported channel and values belong
to the last row. A passing report establishes agreement at the tested
points. Using audit observations for future fitting makes a fresh challenge
necessary for an independent assessment.

### Periodic input effects in vector updates

Set `max_harmonic_trials` on `VectorAffineHistoryRegressor` to try an
unknown frequency on each of the first that many input channels. Zero
(default) disables the search. The `max_frequency` bound is in radians
per unit of the raw channel. No operand, phase or fitted frequency is
required. Each candidate adds sine and cosine of the same phase to the
input vector, allowing the fitted weights to encode different amplitudes
and phase offsets for each output and lag.

Frequency fitting uses training episodes only. With the maximum configured
lags, the learner fits linear nuisance coefficients (offset, inputs and
previous outputs) jointly with the sine and cosine weights. It tries 32
positive frequencies up to the bound, then refines the best interval by
bounded least squares (up to 64 optimizer evaluations). It normalizes
training residuals by channel standard deviation, using one for constant
channels. For the resulting frequency it searches lag orders and feedback
structures and scores complete selection rollouts. Complexity charges each
free matrix weight and four units for the shared frequency, scale
multiplication, sine and cosine.

The affine and enabled product alternatives remain eligible. Schema 3 saves
the selected periodic operand and frequency and reads older schema 1 and 2
models. A fitted equation supports one harmonic input channel. Unexcited
inputs, aliasing, mixtures and frequencies outside the configured interval
can give poor predictions. This option supplies the periodic function family;
it does not test recursive invention of trigonometric operators.

To try additive periodic effects on two distinct inputs, set
`max_harmonic_pair_trials` as well as `max_harmonic_trials`. For example,
limits of one and two, respectively, test the first pair alongside both
single-channel models. The default pair budget is zero. Each pair trial
starts from the two individual frequency estimates and jointly refines
them on the training residuals over the full configured frequency interval.
The search fits the sine/cosine amplitudes for both inputs and allows
different frequencies, phase shifts, output weights and input lags.
Each periodic term incurs the same four-unit feature cost as a single one,
in addition to all fitted matrix coefficients. Read `model.harmonics_`
for the selected ordered sequence of (input index, angular frequency) pairs.

Pairs are tried in input-index order up to the budget. An early cutoff can
miss a later pair, and joint refinement from individual estimates can find a
local minimum. Each candidate supports at most two distinct periodic inputs
combined additively. Schema 4 stores all selected terms and also loads
schemas 1 through 3.

### Interactions between periodic input effects

With at least two periodic channel trials, set `max_interaction_trials` to
a positive number to try interactions on that many distinct channel pairs,
in index order. Zero (default) skips them. Each candidate uses the sine and
cosine of each fitted phase plus the four cross-channel products of those
basis functions. Separate weights at each input lag and output allow mixed
additive and multiplicative effects. The complexity score charges four
extra multiplications plus every additional fitted weight. Simpler candidates
still compete on the same selection episodes.

Frequency estimation profiles out the linear coefficients on training data.
In addition to the single-channel estimates, an eight-by-eight frequency
grid supplies the best starting point in each of four quadrants. The fitter
refines these five starts with bounded least squares (up to 64 evaluations
per start) and keeps the lowest training residual. This raises compute per
pair while reusing the same target calls. The model supports two distinct
inputs with one constant angular frequency per input; varying-frequency
signals can fall outside this family. The `interaction_` flag records the
selected basis. Schema 5 can load earlier vector recurrence models.

### Periodic functions of a derived input

`max_product_phase_trials` lets the vector history estimator use an input
product as the operand of its existing periodic fitter. Each trial chooses
a pair `i <= j` in feature-index order, forms `q[t] = x[t][i] * x[t][j]`,
and estimates an angular frequency in radians per unit of `q` from the
training episodes. The design includes the original inputs, the derived
input, and its sine and cosine at that frequency. The lag search and
complete-model selection then run as usual. The score charges for the
multiplication, shared periodic terms, and all fitted matrix weights.
The pair cap is independent of the raw product and raw periodic trial caps;
zero disables this option.

For two inputs, `VectorAffineHistoryRegressor(max_product_phase_trials=3)`
considers both squares and the cross-product. The fitted `product_` records
the original operands; `harmonic_` points to the appended column holding
their product. Model export prints the expression for that column. Schema 6
preserves the binding and can read earlier saved vector-history models.
This bounded composition covers a single product inside the phase. General
symbolic expression search uses the recursive symbolic backend.

### Searching the expression inside a periodic function

Set `max_phase_expressions` on the vector-history estimator to search for
a scalar expression `q` over the raw input channels. Each candidate uses
the existing immutable expression nodes for variables and binary addition,
subtraction and multiplication. Enumeration proceeds by depth, up to two
binary operations along a path, and stops at the supplied number of trees.
Commutative operators use one orientation; subtraction preserves operand
order. Setting the budget to zero (default) skips this search.

Screening uses training observations. After accounting for the allowed
affine lag terms, it scores eight trial frequencies per tree using sine
and cosine of its current value. At most four trees proceed to continuous
frequency fitting and full lag-order and feedback search. Complete
validation rollouts select among all candidate models. The score charges
each operand-tree node in addition to the periodic feature and fitted
matrix weights. The evaluated columns contain the sine and cosine of
the operand. Schema 7 saves the operand tree, and loads previous schemas.

The depth and screening caps can exclude a useful expression. In
particular, screening at the current step can miss a purely delayed
effect. Periodicity is supplied as a candidate family. The searched
operand appears in `phase_operand_` and in the exported equation.

### Transferring an operand to another scalar search

A fitted vector-history model can provide its discovered arithmetic operand
to a fresh recursive PySR search on another dataset:

```python
operand = donor.phase_operand_
recipient = RecursivePySRRegressor(random_state=0)
recipient.fit(X_train, y_train, validation_data=(X_select, y_select),
              operator_hints=() if operand is None else (operand,))
print(recipient.export_model(expand_operators=False))
```

The optional iterable accepts scalar primitive expression trees. Source
feature references become formal slots in order of first appearance;
repeated occurrences bind to the same slot. Only the inferred function
body transfers. The recipient may apply it to other feature columns or
to expression arguments. Operators must satisfy the recipient grammar,
precision, arity, expansion and active-library bounds. Incompatible
hints produce recorded rejections. A provisional hint joins the grammar
for the first round; the usual model-plus-library score and retirement
rules apply. The first round may seed a single call on the first columns
when enough columns exist. The history distinguishes supplied guesses
from candidates returned by the backend.

When evaluating transfer, keep donor calls, recipient search cost and
independent held-out predictions in the report. This is optional
related-task evidence; ordinary single-dataset discovery still uses
the same fit entry point with no hints.
