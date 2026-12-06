# Synthetic portability evaluation

Run the primary workload-independent check against a fresh wheel using a
Python environment with PySR's normal Python and Julia dependencies available.

```bash
python -m pip wheel . --no-deps --wheel-dir wheelhouse
OPENBLAS_NUM_THREADS=1 PYTHON_JULIACALL_THREADS=1 python benchmarks/synthetic/check_wheel.py \
  --wheel wheelhouse/pysr-2.7.3-py3-none-any.whl --out new-synthetic-run \
  --exclude-token ardupilot --exclude-token arducopter --exclude-token navekf
```

The checker inspects the wheel, installs it in a temporary directory and
runs the copied evaluator in an isolated Python process. Its Python audit
hook rejects reads and directory listings under the original checkout.
Use repeated `--exclude-path` arguments to check additional data directories.
The hook is a Python-level dependency check. The native Julia runtime and
its package caches are available for ordinary symbolic regression.

The scalar arm calls a synthetic two-input function 160 times for training
and 64 times for selection, runs three fresh rounds of PySR within a shared
36-iteration budget, reloads the frozen model, and scores 256 held-out
inputs. Its result includes both the expression and held-out error, including
when the budget is insufficient for exact recovery.

The indexed arm generates three tasks from seeds. The learner receives
flat input buffers, their lengths and observed outputs. Each task runs
twice with identical training and selection queries. One run omits the
guide, and the other gives division followed by product reduction the highest
priority. The fitter can still enumerate the full configured grammar.
The evaluator tests 64 new buffer pairs per task per run, changing both
the operand sizes and the numeric distribution. This arm uses the indexed
induction backend. The scalar arm runs real recursive PySR.

Keep benchmark generators and optional domain adapters outside the installed
package. A new evaluation should define the callable, input contract, and
held-out domain here, while keeping target-specific functions, guesses,
reference names and saved libraries out of the blind discovery input.

## Checkpoint 017

The wheel check scanned 92 members, ran the synthetic evaluator with the
source checkout and prior workload directory excluded, and obtained the
following candidate counts before a validated exact match. Each equation
had zero maximum absolute error on its 64 held-out buffer pairs.

| Learned reduction | No guide | Misleading guide |
|---|---:|---:|
| Minimum of pairwise sums | 28 | 42 |
| Minimum of pairwise differences | 32 | 46 |
| Sum of pairwise products | 37 | 51 |

The scalar run discovered `f1(a) = a*a` and used it twice in the final
equation. The 36-iteration run approximated the overall synthetic function,
with held-out MSE 0.21629 and maximum absolute error 1.61432. No source
path, formula seed or transferred operator was supplied. Thirty-three
scalar, tensor, vector, indexed and callable regression tests passed.
[Full equations and measurements](checkpoints/017/results.json) ·
[Wheel audit](checkpoints/017/wheel-audit.json)

## Checkpoint 018

Run `python benchmarks/synthetic/stateful.py new-history-run` with this
checkout installed. The evaluator repeatedly calls six anonymous stateful
functions with three inputs. Each seed draws new coefficients. One task
uses current and previous inputs, and the other also feeds back its last
output. Both receive identical recovery settings, with no formula or hint.
Each fit uses 32 training and 12 selection episodes of 24 steps. The runner
reloads its selected model and scores 16 new episodes of 128 steps without
supplying observed outputs during prediction.

All six fits selected their generating model family. The largest absolute
error across 12,288 held-out steps was 1.26e-14 (rounded up). These
experiments cover noise-free affine dynamics with known reset boundaries.
[Per-fit results](checkpoints/018/results.json)

## Checkpoint 019

Run `python benchmarks/synthetic/nonlinear_history.py new-transition-run`
with this checkout installed. An anonymous callable takes two current
inputs and returns one scalar at each step. Each estimator receives the
same 24 training and 12 selection episodes of 16 steps. Each frozen model
predicts 12 independent 96-step episodes. The evaluator supplies no
formula, source path, expression seeds or learned operators.

| Seed | Affine test MSE | Symbolic test MSE | Symbolic maximum absolute error |
|---|---:|---:|---:|
| 0 | 0.12226 | 0 | 0 |
| 1 | 0.11912 | 0 | 0 |
| 2 | 0.11957 | 0.03165 | 0.95031 |

With 24 PySR iterations split across three rounds, seeds 0 and 1
selected `y = previous_y * b + a * a`. Seed 2 used a learned unary
offset and missed the recurrence. All three affine runs finished in
under 0.02 seconds. The symbolic fits took 7.4 to 29.1 seconds in a
shared process, including Julia compilation on the first fit. These
results cover one target with observable scalar feedback initialized
to zero. [Equations, timings and errors](checkpoints/019/results.json)

## Checkpoint 020

Run `python benchmarks/synthetic/delayed_history.py new-delay-run` with
this checkout installed. The generator privately chooses a channel and
a delay, stores earlier inputs across calls, and multiplies the delayed
value by the current value of the other channel. The learner can call
and reset the function. Neither the choice nor the product is supplied.
Both arms search the same arithmetic primitives with 24 iterations across
three fresh rounds. Each receives the same 24 training and 12 selection
episodes of 16 steps. Evaluation reloads the models and scores 12 new
episodes of 96 steps per seed.

| Seed | Private delayed input | Previous output only, test MSE | Three input and output lags, test MSE |
|---|---|---:|---:|
| 0 | Second input, 3 calls back | 0.10249 | 0 |
| 1 | Second input, 2 calls back | 0.11184 | 0 |
| 2 | First input, 3 calls back | 0.10906 | 0 |

The three wider-window equations also matched the generator's product in
the post-fit structural check. This check expands learned calls, verifies
the relevant feature layout and compares both product argument orders.
The replay includes zero padding at episode boundaries. The input window
bounds are a configured search capacity shared across all tasks. These
experiments establish behavior for this family of finite delays. The
internal memory representation remains unidentified.

[Equations and timings](checkpoints/020/results.json) ·
[Expanded expression checks](checkpoints/020/ast-audit.json)

## Checkpoint 021

The synthetic callable has three scalar inputs. In the direct task it
selects one of two inputs according to the sign of the third. In the
composed task it compares two inputs and returns a product on one branch.
The generator chooses argument roles by seed. Only the evaluator knows
those roles. Both arms use arithmetic primitives, and the second arm
also permits a generic three-argument conditional. No fitted library or
initial equation is supplied.

```bash
python benchmarks/synthetic/conditional.py direct-run
python benchmarks/synthetic/conditional.py composed-run --composed
python benchmarks/synthetic/conditional.py probe-run --composed --boundary-probes
```

All 18 fits used 24 search iterations across three rounds, 160 training
calls and 64 selection calls. Paired grammar arms received identical query
transcripts. Test inputs include 448 fresh random triples, 32 exact ties
or signed zeros, and 32 adjacent floating-point values. The optional
probe schedule used 56 of the 224 training and selection calls for
randomly chosen coordinate zeros and ties.

| Task and query sampling | Arithmetic-only exact runs | With conditional exact runs | Conditional test MSE by seed |
|---|---:|---:|---|
| Direct, uniform | 0/3 | 3/3 | 0, 0, 0 |
| Composed, uniform | 0/3 | 0/3 | 0.04215, 0.03302, 0.04432 |
| Composed, with boundary probes | 0/3 | 1/3 | 0.06709, 0.03906, 0 |

“Exact” here means zero maximum absolute error on all 512 held-out calls.
In the uniform composed runs, seeds 1 and 2 returned the correct value on
every random triple and both sides adjacent to a tie. Both selected the
wrong branch at equality. With probes, seed 2 selected an equivalent nested conditional
expression. Seeds 0 and 1 had higher test MSE with probes. Sampling a
boundary gives selection evidence about it, while the search still has
to propose an appropriate equation. A direct switch exercises the supplied
primitive. The composed task also requires finding the predicate and branch
expressions. [Direct results](checkpoints/021/direct.json) ·
[Composed results](checkpoints/021/composed.json) ·
[Boundary-probe results](checkpoints/021/probes.json)

## Checkpoint 022

The conditional seeder uses training residuals to combine expression fragments
from earlier PySR rounds. Each predicate splits the training rows in two. For
each side, the seeder chooses a branch expression by squared error. One
variant also tries a single configured primitive applied to feature leaves
from the archive. The learner receives the same callable, query schedule
and primitive grammar in each conditional comparison.

```bash
python benchmarks/synthetic/conditional.py archive-run --composed --boundary-probes --conditional-seed-pool 96 --archive-only
python benchmarks/synthetic/conditional.py mutation-run --composed --boundary-probes --conditional-seed-pool 96
python benchmarks/synthetic/conditional_transfer.py second-family-run
python benchmarks/synthetic/conditional_audit.py mutation-run
```

| Task, with 512 held-out calls per model | Ordinary staged seeds | Archived fragments | Fragments plus single primitive applications |
|---|---:|---:|---:|
| Compare inputs and return a product or input (seeds 0–2) | 1/3 exact | 1/3 exact | 3/3 exact |
| Test a product and return a difference or quadratic (seeds 3–5) | 0/3 exact | untested | 1/3 exact |

“Exact” means zero maximum absolute error over random, equality or zero,
and adjacent floating-point test inputs. The first comparison reuses the
unmodified conditional-arm results from checkpoint 021, with byte-identical
training and selection calls. The fragment-only arm recovered seed 0
and lost seed 2. With primitive applications, all three winning equations
were submitted as seeds and returned on the PySR front in round two.
Seeding added 0.008–0.010 seconds per fit on those three runs. Each used
24 PySR iterations, with additional between-round fragment evaluations.

On the second task, the recovered seed-3 equation was
`where_positive(x2 * x1, x2 - x0, x0 * x0 + x1)`. Seeds 4 and 5 found
the sign test and difference but approximated the quadratic branch.
Their held-out MSEs were 0.04822 and 0.04294. No run received a
workload-specific formula seed or a checkpoint from another fit.

[Equations and measurements](checkpoints/022) include failed runs.
The audit records backend evaluations, seed-search costs, description
lengths and the rounds in which a proposed winner returned from search.

## Checkpoint 023

`conditional_branch_trials` lets a later search round build larger branch
expressions using the configured primitives and fragments of prior models.
Each candidate is scored against the training observations on the relevant
side of each predicate. None of the expressions below were supplied as guesses.

```bash
python benchmarks/synthetic/conditional_transfer.py quadratic-run --branch-trials 768
python benchmarks/synthetic/switching_history.py feedback-run
python benchmarks/synthetic/conditional_audit.py quadratic-run
python benchmarks/synthetic/conditional_audit.py feedback-run
```

| Target | Earlier conditional seeder | With branch trials |
|---|---:|---:|
| Return a difference or quadratic based on the sign of a product | 1/3 seeds exact | 3/3 seeds exact |
| Switch between a product and a difference based on previous output | 2/3 seeds exact | 3/3 seeds exact |

The first row compares seeds 3–5 against checkpoint 022 on identical
queries and 512 held-out calls per fit. Every winning equation in the
new arm returned from PySR in round two. The second row compares
seeds 6–8 with matched resettable calls. The evaluator's update was
`y[t] = b*(a+b) if y[t-1] > a else b-a`, initialized with zero.
The learner received two inputs and one scalar return on each call.
Each frozen model rolled forward independently over six continuous-input
and six discrete-input episodes of 96 steps. “Exact” in the table means
zero maximum absolute error on every held-out output. Each fit had 24
PySR iterations. Branch refinement added up to 768 candidate evaluations
per subsequent round. The measured total seeding time across rounds for
the new arm was 0.060–0.123 seconds per fit.

The evaluator also checked numerical equivalence for **every finite input
sequence from reset** on a specified discrete domain. Each of the two
arguments ranges over {-1, -0.5, 0, 0.5, 1}. The evaluator knows from
the reference source and the saved model layout that the entire state
of each system is its previous output. Starting at zero, it checks all
25 next input pairs at each reachable pair of states, tracking the two
outputs by float64 bit pattern. All three refined models matched on all
325 transitions from the 13 reachable pairs. Before refinement, seed 8
failed on the first call with inputs (-1, -1), returning 1.3655992096
where the reference returned 2. This exhaustive check depends on the
known state contract and the finite alphabet. The continuous-input
result comes from sampled episodes.

[Per-model equations, costs and finite-domain verdicts](checkpoints/023)

## Checkpoint 024

A repeatedly called synthetic function normally returns zero. It returns
one when its most recent inputs match a private sequence. The numerical
alphabet is {0, 1, 2}. The discrete learner receives the alphabet, a scalar
step callable and a reset callback. Each strategy uses the same settings
across all three private sequence lengths. Learning produces a Mealy
transition table; the symbolic expression search is a separate backend.

```bash
python benchmarks/synthetic/hidden_stream.py six-run
python benchmarks/synthetic/hidden_stream.py seven-run --length 7
python benchmarks/synthetic/hidden_stream.py eight-run --length 8
python benchmarks/synthetic/hidden_stream.py eight-run --audit-only
```

| Probe strategy | Six symbols | Seven symbols | Eight symbols |
|---|---:|---:|---:|
| Random episodes of 6 calls | 10/12 | 0/12 | 0/12 |
| Random episodes of 32 calls | 12/12 | 10/12 | 8/12 |
| Short systematic continuations and distinguishing suffixes | 12/12 | 0/12 | 0/12 |
| Overlapping windows, episodes up to 32 calls | 12/12 | 12/12 | 8/12 |

Counts are models independently verified equivalent on every finite sequence
over the alphabet from reset. Verification checks each reachable combination
of reference memory and inferred state on all three next inputs. It writes
a shortest distinguishing word on failure. The reference memory contract
comes from the generator source and is used exclusively by the evaluator.

Each fit had a ceiling of 3,500 episodes and 25,000 calls. The corresponding
per-hypothesis allowances were 1,100 short random challenges, 206 long random
challenges, 1,100 systematic challenges or 6,600 requested window symbols.
Actual costs differ. For the seven-symbol tasks the window arm used 90,420
calls across twelve fits, compared with 161,460 for long random episodes.
The window schedule fits order seven at this allowance. Four eight-symbol
targets stayed indistinguishable from an always-zero response on its tests.
The independent comparison found them. No run exhausted its global budget.

For seed 0 and length six, the restored six-state table returns
`(0, 0, 0, 0, 0, 1)` on `(0, 1, 2, 1, 2, 1)`. The corresponding short
random search returned a one-state model that predicts six zeros.
[Six-symbol results](checkpoints/024/six.csv) ·
[Seven-symbol results](checkpoints/024/seven.csv) ·
[Eight-symbol results](checkpoints/024/eight.csv)

## Checkpoint 025

The three strategies begin with identical order-seven coverage over the
three-symbol alphabet. With a per-hypothesis allowance of 6,600 calls and
a maximum episode length of 32, complete coverage consumes 2,697 calls.
The two fill strategies spend the remaining 3,903 calls on longer histories.
Random filling samples symbols independently. Novel filling favors
continuations that have not yet followed the current seven-symbol window.

```bash
python benchmarks/synthetic/hidden_stream.py run-eight --length 8 --compare-fill
python benchmarks/synthetic/hidden_stream.py run-eight --audit-only
```

| Private trigger length | Complete cycle only | Random fill | Novel fill |
|---|---:|---:|---:|
| 7 | 12/12 | 12/12 | 12/12 |
| 8 | 8/12 | 10/12 | 12/12 |
| 9 | 2/12 | 4/12 | 3/12 |

The learner received the same input contract and budget ceilings throughout.
For seed 0, a full challenge suite visited 2,102 distinct eight-symbol
windows before filling, 3,797 with random filling and 5,027 with novel
filling. Exact recovery and actual calls varied by target. For length eight,
actual calls totaled 84,546, 145,731 and 175,219 across twelve fits for
the three strategies respectively. Discovering a counterexample can trigger
another round of model refinement and challenges.

All 108 frozen verdicts were rechecked through `StreamMachine.verify`
using a reference state derived from generator source. Counts require
agreement on every finite sequence over the input alphabet from reset.
The CSVs retain a shortest distinguishing input for each failed model.
[Length seven](checkpoints/025/seven.csv) ·
[Length eight](checkpoints/025/eight.csv) ·
[Length nine](checkpoints/025/nine.csv)

## Checkpoint 026

The callable receives two binary arguments per step and returns two numeric
flags together. The evaluator runs a coupled recurrence and two independent
modular counters, choosing their output flags with four seeds. The learner
receives only the four allowed argument pairs, a callable and a reset callback.
It learns either a joint table or a separate scalar table for each output.

```bash
python benchmarks/synthetic/joint_stream.py joint-run
python benchmarks/synthetic/joint_stream.py joint-run --audit-only
```

| Workload | Equivalent joint fits | Joint representation after factoring | Joint calls | Separate calls |
|---|---:|---|---:|---:|
| Coupled recurrence | 4/4 | One 3-state table for both flags | 8,208 | 8,736 |
| Independent counters | 4/4 | A 5-state table and a 7-state table | 49,619 | 25,897 |

Calls are summed over four fits per method. The separate arm fits both
channels independently, dividing the 6,000-episode and 60,000-call ceilings
and the 120 random challenges per hypothesis equally between them. All
eight per-channel pairs were equivalent as well. Independent fits can
repeat calls to the target. Joint fitting pays the cost of identifying
its reachable state combinations before factoring.

For the independent counters, the original joint representation had 35 rows
and four input columns. Counting one next-state number and two outputs per
cell gives 420 numbers. The factored tables store 96 numbers plus two
channel indices. Together they can still represent all 35 state combinations.
For the coupled recurrence (seed 0), the four successive input pairs
`(1,0), (0,1), (1,1), (0,0)` produce the joint outputs
`(1,1), (1,0), (0,0), (0,0)` from reset.

Every saved model was reloaded, its transcript replayed against the reference,
and its reachable state pairs exhaustively compared with the reference on all
four input symbols. Each post-fit factor passed the same comparison for its
own output channels. These checks cover every finite input sequence from
reset on the declared alphabet. [Per-fit results](checkpoints/026/results.json)

### Checkpoint 027 — continuous vector feedback

Two search arms observed identical calls to resettable synthetic functions.
Each fit used 320 training calls and 128 selection calls. Each frozen model
then ran on 12 new episodes of 96 steps, six times the training episode
length. Inputs were uniform on the square [-1, 1]². The table reports the
largest absolute held-out output error across all three seeds and both channels.

| Synthetic update | Diagonal-only search | Diagonal and dense search | Feedback selected by joint search |
|---|---:|---:|---|
| Coupled affine | 1.2352 | 6.67e-15 | Dense, 3/3 |
| Independent affine | 7.11e-15 | 7.11e-15 | Diagonal, 3/3 |
| Coupled with input product | 1.7650 | 1.5221 | Dense, 3/3 |

The last workload adds a product of the two inputs, outside the affine
grammar. All six fits on this workload missed it. The comparison measures
the value of allowing cross-channel feedback given an affine hypothesis
class. It does not test invention of matrix multiplication or establish
equivalence over a continuous domain.

Run from the repository root in a PySR environment:

```sh
PYTHONPATH=. python benchmarks/synthetic/vector_history.py vector-runs
PYTHONPATH=. python benchmarks/synthetic/vector_history.py vector-runs --audit-only
```

The audit reloads every model, repeats the held-out measurements and checks
that paired fits saw identical query logs. [Equations and per-fit measurements](checkpoints/027/results.json)

The checkpoint run completed 18 fits and passed the independent-process
reload audit. The vector-history, recursive callable, recursive scalar, and
finite-stream test suites passed together (49 tests).

### Checkpoint 028 — optional input products in continuous vector updates

Both arms allow full output feedback. On identical query transcripts, one
arm searches affine recurrences and one additionally tries each of the three
possible input products individually. Five synthetic families, three seeds,
and the same reset, query and held-out replay protocol as checkpoint 027
give 30 fits. Each fit saw 320 training and 128 selection calls. Each frozen
model then predicted 1,152 held-out steps. Worst absolute held-out errors:

| Synthetic update | Affine | Product trials enabled | Selected product over three seeds |
|---|---:|---:|---|
| Coupled affine | 6.66e-15 | 6.66e-15 | None in all three |
| Independent affine | 7.11e-15 | 7.11e-15 | None in all three |
| Input cross-product | 1.522 | 4.44e-15 | First × second in all three |
| Squared second input | 0.792 | 3.28e-15 | Second squared in all three |
| Sinusoidal first input | 1.538 | 1.586 | First squared twice, cross-product once |

The sinusoidal control illustrates a false positive. Selection favored a
product on every seed although the added term in the generator was a sine.
An equation selected on sampled calls is a hypothesis about the function.
Neither comparison used generator code, operand hints or test observations
during fitting. The expanded search used more computation on the same calls.

Run the two commands from checkpoint 027 with a fresh output directory and
add `--compare-products` to both. A separate process reproduced all 30
measurements from the saved models. The four scoped test suites passed
(53 tests). [Per-fit equations, errors and timings](checkpoints/028/results.json)

### Checkpoint 029 — counterexamples for frozen vector updates

We challenged all 30 saved models from checkpoint 028 without refitting.
Per model, we used 12 fresh episodes of 64 steps on [-1,1]² and required
absolute error at most 1e-10 on both channels. Every model saw all four
episode types (independent uniform, constant, step, and random corners).
There were 23,040 target calls plus one replay per failing model.

| Frozen model family | Affine arm passing | Optional-products arm passing |
|---|---:|---:|
| Coupled affine | 3/3 | 3/3 |
| Independent affine | 3/3 | 3/3 |
| Cross-product | 0/3 | 3/3 |
| Squared input | 0/3 | 3/3 |
| Sinusoidal | 0/3 | 0/3 |

One input after reset was sufficient to falsify each of the 12 failing
models. We replayed all 12 stored prefixes. For the seed-zero sinusoidal
target, the product model predicted -0.014020 for channel zero at input
(0.187632, 0.761763); the callable returned 0.285699.
The 18 passing models have sampled evidence within this domain.

After generating the checkpoint 028 `vector-runs` directory, run:

```sh
PYTHONPATH=. python benchmarks/synthetic/challenge_history.py vector-runs challenge.json
```

[Full inputs, tolerances and replay values](checkpoints/029/results.json)

The challenge, vector history, recursive callable, recursive scalar and
finite-stream test suites passed (56 tests). Repeating the challenge in a
fresh process produced an identical JSON report.

### Checkpoint 030 — periodic input effects in coupled vector updates

The two arms use the same three input-product trials and allow dense
feedback. The extended arm also fits one shared sine/cosine frequency on
each of the two inputs in turn. It never sees the generator or its
parameters. There are 42 fits (seven families, three seeds, two arms).
Each paired fit received identical 320 training and 128 selection calls.
Frozen models were evaluated on 1,152 uniform held-out steps per fit and
a separate fresh challenge of 768 steps with absolute tolerance 1e-10.

| Target | Worst uniform error, existing search | Worst uniform error, periodic option | Challenge passes with option |
|---|---:|---:|---:|
| Coupled affine | 6.66e-15 | 6.66e-15 | 3/3 |
| Independent affine | 7.11e-15 | 7.11e-15 | 3/3 |
| Cross-product | 4.44e-15 | 4.44e-15 | 3/3 |
| Squared input | 3.28e-15 | 3.28e-15 | 3/3 |
| Sinusoidal first input | 1.586 | 9.60e-15 | 3/3 |
| Phase-shifted second input | 1.596 | 9.33e-15 | 3/3 |
| Periodic effects on both inputs | 3.863 | 2.417 | 0/3 |

On the first sinusoidal workload each extended fit selected channel zero
and frequency 3. On the phase-shifted family each selected channel one;
the fitted frequencies were 1.59216, 9.07927 and 5.77472 radians per
input unit. All nine baseline fits on the three periodic families failed
the challenge. The two-channel family exceeded the extended model's
one-channel limit. Median collection-and-fit times on this machine were
0.014 s (baseline) and 0.035 s (extended).

Run and recheck the experiment from the repository root:

```sh
PYTHONPATH=. python benchmarks/synthetic/vector_history.py periodic-runs --compare-harmonics
PYTHONPATH=. python benchmarks/synthetic/vector_history.py periodic-runs --compare-harmonics --audit-only
```

A fresh process reproduced the per-model records. The five scoped test
suites passed (58 tests). [Equations, timings, errors and challenge witnesses](checkpoints/030/results.json)

### Checkpoint 031 — additive periodic effects on two inputs

The baseline considers both individual input channels for periodic effects;
the extended arm also fits one two-channel candidate. The two arms receive
identical callable transcripts (320 training and 128 selection calls).
Each frozen model predicts 1,152 held-out uniform steps and then undergoes a
separate 768-step challenge at absolute tolerance 1e-10, with fresh seeds for
both evaluations. Worst uniform errors across three seeds:

| Synthetic workload | Individual channels | Pair trial enabled | Challenge passes with pair option |
|---|---:|---:|---:|
| Coupled affine | 7.99e-15 | 7.99e-15 | 3/3 |
| Squared input | 3.55e-15 | 3.55e-15 | 3/3 |
| One phase-shifted input | 9.66e-15 | 9.66e-15 | 3/3 |
| Additive, equal frequencies | 2.404 | 6.00e-15 | 3/3 |
| Additive, different frequencies | 1.632 | 2.04e-14 | 3/3 |
| Product of two periodic signals | 2.033 | 2.033 | 0/3 |

For seed zero of the distinct-frequency workload, the selected frequencies
were 5.131821 and 1.592157 radians per input unit. All six additive targets
failed the baseline challenge and passed with the pair option. All three
product targets yielded counterexamples in both arms. These measurements
test the bounded recurrence estimator on synthetic callables. They do not
establish universal behavioral equivalence or invention of trigonometry.

```sh
PYTHONPATH=. python benchmarks/synthetic/vector_history.py pair-runs --compare-pairs
PYTHONPATH=. python benchmarks/synthetic/vector_history.py pair-runs --compare-pairs --audit-only
```

[Per-fit equations, timings and challenge witnesses](checkpoints/031/results.json)

All 36 records reproduced after model reload in a fresh process. The same
loader reproduced the 42 archived checkpoint 030 records. The five scoped
test suites passed (59 tests).

### Checkpoint 032 — multiplicative periodic effects in vector updates

Both arms search affine, input-product, single-periodic and additive
two-channel updates. The extended arm also tries a pair whose sine/cosine
terms can multiply each other. All coefficients and both frequencies are
estimated from numerical calls. Neither the operands nor generator
coefficients are supplied to the estimator.

In a three-seed pilot, refining the best coarse frequency pair recovered
all three pure products but missed one mixed sum-and-product target.
That model's held-out maximum error was 0.867. We used this development
finding to change the optimizer to five bounded starts. The final comparison
includes the original seeds and a fourth generator seed; its uniform replay
and challenge seeds differ from the pilot. Each fit uses 320 training and
128 selection calls. Evaluation uses 1,152 uniform steps and a separate
768-step challenge on [-1,1]² with absolute tolerance 1e-10.

| Target | Worst uniform error, additive search | Worst uniform error, interactions enabled | Challenge passes with interactions enabled |
|---|---:|---:|---:|
| Coupled affine | 7.55e-15 | 7.55e-15 | 4/4 |
| Additive periodic | 1.55e-14 | 1.55e-14 | 4/4 |
| Product of periodic signals | 1.98 | 6.99e-15 | 4/4 |
| Sum and product of periodic signals | 1.71 | 9.99e-15 | 4/4 |
| Quadratic phase (chirp) | 1.22 | 1.27 | 0/4 |

Median collection-and-fit time was 0.046 s for the additive search and 0.152 s with interactions enabled.
The quadratic-phase control remained outside the model family. Each
frozen model was reloaded in a fresh process and the records reproduced.
The new loader also reproduced all 36 checkpoint 031 records. The five
scoped test suites passed (60 tests).

```sh
PYTHONPATH=. python benchmarks/synthetic/vector_history.py interaction-runs --compare-interactions
PYTHONPATH=. python benchmarks/synthetic/vector_history.py interaction-runs --compare-interactions --audit-only
```

[Equations, timings, and counterexamples](checkpoints/032/results.json)

### Checkpoint 033 — periodic functions of derived inputs

The baseline includes the periodic interactions from checkpoint 032. The
extended arm additionally tries applying the existing periodic fit to the
three possible input products. Both arms see identical transcripts of 320
training and 128 selection calls per fit. Frozen models predict 1,152
independent uniform steps and face a separate 768-step challenge with
absolute tolerance 1e-10 on [-1,1]². Each row covers four seeds.

| Synthetic target | Worst uniform error, baseline | With derived operands | Challenge passes with derived operands |
|---|---:|---:|---:|
| Affine feedback | 7.99e-15 | 7.99e-15 | 4/4 |
| Product of periodic signals | 7.55e-15 | 7.55e-15 | 4/4 |
| Quadratic phase on first input | 1.44 | 3.33e-15 | 4/4 |
| Phase depending on cross-product | 2.21 | 9.33e-15 | 4/4 |
| Phase depending on sum of squares | 2.72 | 2.65 | 0/4 |

Each quadratic-phase fit selected the first input squared. Every
cross-product-phase fit selected the two distinct inputs. The latter
workload also contained a linear contribution from that same product.
The baseline failed the challenge on all eight of those workloads.
One sum-of-squares run selected a cross-product phase and still failed
the independent challenge. The search supplied the candidate operations;
the operand choice and frequency used only numerical observations.

```sh
PYTHONPATH=. python benchmarks/synthetic/vector_history.py composed-runs --compare-product-phases
PYTHONPATH=. python benchmarks/synthetic/vector_history.py composed-runs --compare-product-phases --audit-only
```

[Per-fit equations, timings and counterexamples](checkpoints/033/results.json)

Fresh processes reproduced all 40 new records and all 40 archived
checkpoint 032 records. The five scoped test suites passed (61 tests).

### Checkpoint 034 — searching the operand of a periodic function

On four seeds the baseline was the full checkpoint 033 search. The extended
arm additionally screened up to 256 arithmetic expression trees, with
at most four proceeding to frequency refinement and model selection.
No generator expression was passed to the learner. Both arms received
identical training and selection transcripts (320 and 128 calls respectively).
Each frozen model predicted 1,152 independent uniform steps and faced a
separate 768-step challenge on [-1,1]², with absolute tolerance 1e-10.

| Synthetic target | Worst uniform error, previous search | With operand search | Passing fresh challenges with operand search |
|---|---:|---:|---:|
| Affine feedback | 6.66e-15 | 6.66e-15 | 4/4 |
| Phase depending on one square | 3.55e-15 | 3.55e-15 | 4/4 |
| Phase depending on sum of squares | 2.47 | 5.11e-15 | 4/4 |
| Phase depending on a signed difference | 2.44 | 8.66e-15 | 4/4 |
| Exponential phase | 2.81 | 2.90 | 0/4 |

All four sum-of-squares runs selected `q = (x0*x0) + (x1*x1)`.
All four difference runs selected `q = x1 - x0*x1`, the negative of
the generator's operand. Sine changes sign and cosine is even, so fitted
output weights can represent either choice. The baseline failed on all
eight. Neither arm recovered the exponential phase. Median collection
and fitting took 0.282 s and 0.398 s respectively on this machine.

```sh
PYTHONPATH=. python benchmarks/synthetic/vector_history.py operand-runs --compare-expression-phases
PYTHONPATH=. python benchmarks/synthetic/vector_history.py operand-runs --compare-expression-phases --audit-only
```

[Selected equations, measurements and counterexamples](checkpoints/034/results.json)

The five scoped test suites passed (62 tests). Fresh processes reproduced
all 40 new records and the 40 records from checkpoint 033.

### Checkpoint 035 — using an inferred operand in real PySR search

A donor vector recurrence fit on synthetic callable observations selected
`g(a,b) = a*a + b*b`. It used 320 training and 128 selection calls.
The recipient scalar search was given this learned operator provisionally,
with a single initial call on the first two columns. The baseline used
the same recursive driver with ordinary discovery enabled. Both arms
used 12 iterations split over two fresh serial PySR searches, 160 training
rows and 80 selection rows per seed. Test error uses 512 fresh rows.

| Recipient | Maximum test error without transfer (seeds 0, 1) | With transfer |
|---|---|---|
| Product on disjoint pairs | 1.346, 1.392 | 0, 0 |
| Linear control | 0, 0 | 0, 0 |

For seed zero PySR selected `g(x3,x2) * g(x0,x1)`. The encompassing product
was never provided as a target-specific guess. Both transferred winners
used two calls, with total model-plus-definition length 17 and expanded
size 15. The linear winners omitted the hint on both seeds. Search costs
in evaluations varied despite equal iteration budgets; wall times include
cold compilation for the first fit. Donor inference is measured separately.
This related-task experiment measures transfer on synthetic functions and
adds zero entries to native application coverage.

```sh
PYTHONPATH=. python benchmarks/synthetic/operand_transfer.py transfer-runs
PYTHONPATH=. python benchmarks/synthetic/operand_transfer.py transfer-runs --audit-only
```

All eight saved recipient results reproduced after reload. The five scoped
test suites passed (63 tests). [Equations and measurements](checkpoints/035/results.json)
