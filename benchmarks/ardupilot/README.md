# Recovering behavior from compiled ArduPilot functions

Checkpoint 001 pins the upstream [ArduCopter 4.5.7 tree](https://github.com/ArduPilot/ardupilot/tree/2a3dc4b7bf2507120f7378a7b2fde73185e0c325).
The host-native harness compiles unmodified C++ using the SITL board selection.
It calls actual library functions and feeds only input and output numbers to
the scalar recursive estimator. This harness runs separately from a simulated
vehicle and the earlier EKF flight-log experiment.

[EKF2 next-day plan](EKF2-NEXT-DAY.md) · [Recursive design strategy](../../RECURSIVE-STRATEGY.md)

## Coverage ledger

Through checkpoint 039, **51 of 21,986 indexed source definitions (0.232%)**
have agreement evidence on a recorded domain. Of these, 44 have an exhaustive
check on at least one specified finite domain and seven have source-comparison
evidence only. One further definition has a source-only observation;
21,934 remain unassessed. Some positive rows also have failures on other domains.

| Source area | Definitions with agreement | Indexed definitions |
|---|---:|---:|
| AP_Math | 42 | 589 |
| Filter | 3 | 131 |
| AP_NavEKF2 | 5 | 222 |
| AP_NavEKF3 | 1 | 283 |

The inventory is for revision `2a3dc4b7bf2507120f7378a7b2fde73185e0c325`.
Coverage of distinct algorithms is unknown. The five EKF2 library entries
cover isolated functions; full EKF2 recovery remains open. Later synthetic
experiments exercise the generic learner and add no native coverage rows.
[Cumulative counts](checkpoints/039/summary.json)

| Task | Evidence at checkpoint 001 |
|---|---|
| Vector2 float squared length, dot and cross products | Three selected trees match the corresponding upstream single-return arithmetic trees under commutative operand swaps and a redundant float cast. |
| Five-slot float moving average | Predictions agree within tolerance at the second and fifth sample after explicit reset. State transitions and rollover are open. |
| ArduPilot EKF2 | Prior SITL work predicted one component of vertical velocity. Full estimator and version identification remain open. |
| Remaining system | Unassessed. The inventory lists source function definitions independently of recovery status. |

The inventory counted 21,986 definitions in 3,018 tracked C/C++-family
files. It scans the pinned git archive, including tests, headers and tools.
718 files had parser errors. Macros, build configuration, third-party
submodules, code generated during the build, and functional equivalence
across specializations require separate accounting. No percentage of all
algorithms follows from the function count.

Each scalar fit used 192 training and 96 selection rows, with 36 PySR
iterations split over three rounds. The frozen model was reloaded and tested
on 512 interpolation rows, 512 wider-range rows and zero, signed unit-basis
and constant-vector probes. The mixed absolute and relative tolerances were
both 2e-5. The source-tree comparison is a separate post-fit audit confined
to three float32 arithmetic bodies. It preserves operation grouping and has
no rules for approximating or flattening arithmetic.

## Reproduce and resume

Install the recursive PySR checkout, g++, and the inventory dependencies
`tree-sitter==0.25.2 tree-sitter-cpp==0.23.4 tree-sitter-c==0.24.1`.
Point ARDUPILOT_SOURCE at a clean checkout of ArduCopter 4.5.7.

```bash
python benchmarks/ardupilot/inventory.py --source "$ARDUPILOT_SOURCE" --revision 2a3dc4b7bf2507120f7378a7b2fde73185e0c325 --out ap-index
PYTHON_JULIACALL_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/ardupilot/run.py --source "$ARDUPILOT_SOURCE" --out ap-run
python benchmarks/ardupilot/compare_source.py --source "$ARDUPILOT_SOURCE" --run ap-run
```

Rerunning the same command loads the run manifest and skips tasks with
committed result files. Each task writes its model, metrics and log events.
Exceptions are logged and propagate. The repository checkpoint contains
the manifest, completed progress log, per-task metrics and structural audit.

## Checkpoint 002: function as input

The recovery criterion is behavioral equivalence on an explicit domain. A
sampled test, an exhaustive finite-domain check and a source comparison are
recorded as distinct evidence. The live entry point accepts a Python or
Python-bound native callable, its argument ranges, and available source.
It chooses arguments, repeatedly calls the function, and records each input
and return in queries.jsonl. Native source is compiled into the implementation
under test; the manifest records its digest. With a reset callback, the
pipeline maintains one instance throughout each episode and uses no teacher
outputs during prediction.

```python
from pysr.recursive.callable import recover_callable

model = recover_callable(function, bounds=[(-2, 2), (-2, 2)],
                         source=source_file, output="new-function-run")
```

The stateless backend uses recursive PySR. The stateful backend estimates
causal affine input-history rules and chooses the memory length by validation
over complete independent episodes. It fits the startup coefficients
separately and searches orders one through twelve by default. This backend
can represent bounded linear input memory. Hidden nonlinear and feedback
states require additional model families.

Two callable bindings were exercised in-process. One invoked
Vector2f::length_squared on each query. The other invoked the same upstream
AverageFilterFloat_Size5::apply object repeatedly and called its reset at
episode boundaries. The latter had 48 training and 24 selection episodes
of 32 samples each. It selected five taps. During startup it recovered
approximately equal weights over the available samples. After five samples
each of its five weights was approximately 0.2.

* All 49 coordinate pairs in {-3,...,3}² matched the squared norm exactly.
* All 6,561 length-eight sequences over {-1,0,1}, starting at reset,
  matched at all eight steps within absolute and relative tolerance 2e-5.
  This covers all shorter prefixes and rollover. Maximum absolute error in
  the callable run was 3.95e-8.
* A separate stream run used variable-length training episodes and also
  tested 12,721 steps on 64 longer random sequences in [-20,20]. Its maximum
  absolute error there was 1.58e-6. Long arbitrary streams outside the
  exhaustive domain remain unverified.
* The checkpoint-001 frozen scalar models were checked on the full
  Cartesian grid {-3,...,3} for every input. Observation counts and
  errors are in checkpoints/002/scalar_grid.json.

```bash
python benchmarks/ardupilot/domain_eval.py --source "$ARDUPILOT_SOURCE" --scalar-run ap-run --out ap-domain
python benchmarks/ardupilot/function_input.py --source "$ARDUPILOT_SOURCE" --out new-live-run
```

Use a new directory for each live run. The complete per-call logs and frozen
models are stored there. The repository checkpoint retains the summaries,
learned stateful coefficients, and progress log.

## Checkpoint 003: internal feedback

The live entry point now accepts `feedback=True` with a resettable scalar
callable. It fits both input-only histories and affine recurrences with
input and output lags. The first d samples after reset have separate
input-only initialization rules. Training uses measured past outputs.
Selection and verification roll out from reset using only the model's
own previous predictions. The score includes normalized rollout error and
a charge per fitted coefficient. A separate model is fit for each fixed
filter configuration.

The benchmark repeatedly calls upstream `LowPassFilter2p<float>::apply`
and `reset()` on a live object. It supplies a sample rate of 100 Hz and
requested cutoffs of 0, 5, 20 and 50 Hz. Upstream caps the last value at
40 Hz. The learner sees scalar input/output episodes and their reset
boundaries. It does not receive internal filter delays or the configuration
coefficients. Fit used 32 training and 16 selection episodes of 64 samples.

The exhaustive verification domain is every eight-sample stream over
{-1, 0, 1} after reset at each fixed configuration, including every prefix.
The acceptance rule is absolute error <= 2e-5 + 2e-5 times absolute native
output. A separate sampled stress test uses 32 streams of length 256 per
configuration with inputs uniform in [-10,10]. Reconfiguration midstream,
arbitrary frequencies and other numeric specializations remain open.

```bash
PYTHON_JULIACALL_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/ardupilot/feedback_input.py --source "$ARDUPILOT_SOURCE" --out new-feedback-run
```

### Checkpoint 004 — live byte-buffer functions

With the pinned ArduPilot checkout and build dependencies described above, run

```bash
python benchmarks/ardupilot/byte_input.py --source "$ARDUPILOT_SOURCE" --out new-byte-run
```

The runner compiles upstream `AP_Math/crc.cpp`. For each function it passes
a callable and unsigned result width to `fit_byte_callable`. Non-buffer
arguments have the fixed values in `byte_probe.cpp`. Training calls the
function on the empty buffer and on 512 generated prefixes. The previous
prefix output is the candidate state. The learner tries an affine update
modulo the output word size, then an affine update over individual bits
using XOR. It solves for the coefficients from observed transitions.
These two operator families are supplied priors. Their fitted coefficients
and initial states come from live calls. This path runs independently of
the scalar PySR equation search.

After serialization and reload, the runner compares each fitted model
bit-for-bit against the compiled function. Checkpoint 004 matched 17 of 19
functions on all 65,793 byte strings of length zero through two. Each also
matched on 256 sampled longer strings. The exhaustive claim is limited to
the short strings and the parameter values in the wrapper. Both candidate
families failed training on `crc_sum8_with_carry` and `crc_fletcher16`.
See [per-function decisions](checkpoints/004/progress.jsonl) and
[fitted models](checkpoints/004/models.json). Each new run also writes
every training query to the target's `queries.jsonl`.

### Checkpoint 005 — coupled byte updates

The same byte-input command now recovers all 19 functions in the checkpoint
004 suite on the same finite domain. All 19 also passed the longer sampled
checks. The old 17 fitted models are identical. [Run ledger](checkpoints/005/progress.jsonl)
and [serialized models](checkpoints/005/models.json).

When the two whole-word hypotheses fail, the learner splits an 8-, 16-,
24- or 32-bit output into bytes. Each next byte can depend on a constant,
the input byte and every prior output byte, with coefficients in {-1,0,1}.
It tries three common arithmetic rules for all lanes together. These
reduce modulo 256, reduce modulo 255, or preserve values in [0,255] and
reduce values outside that range modulo 255. It tries sparse rows first.
Fourteen extra training calls on all buffers of lengths 1–3 over {0,255}
probe whether the function distinguishes the two representations of zero.
The learner uses these arithmetic rules as priors. It estimates the
initial state and chooses the rules and coefficients from observed calls.

The two newly fitted models admit a direct source check for every input
buffer of representable length. In each case the following argument applies
to the pinned revision and assumes readable input for the declared length.

* **Fletcher16.** Let L and H be the low and high output bytes. Both start
  at zero. The fitted rows give L' = (L + b) mod 255 and
  H' = (H + L + b) mod 255. Upstream adds the freshly updated L' to H.
  Since L' and L + b have the same residue, both updates yield the same
  H'. Both pack H and L into the same return word, so equality holds
  after every prefix by induction.
  [Upstream loop](https://github.com/ArduPilot/ardupilot/blob/2a3dc4b7bf2507120f7378a7b2fde73185e0c325/libraries/AP_Math/crc.cpp#L441-L450)
* **Sum with carry.** The fitted state S starts at 255. The fitted row
  computes S − b, adding 255 if the result is negative. Let A be the
  upstream accumulator before a byte. Initially S = 255 − A. The largest
  possible A + b is 510. Upstream's carry fold yields A + b when that
  sum is at most 255, and A + b − 255 otherwise. Complementing either
  result gives exactly the fitted update, preserving S = 255 − A after
  every byte. This also accounts for the distinct outputs on an empty
  buffer and on one byte equal to 255.
  [Upstream loop](https://github.com/ArduPilot/ardupilot/blob/2a3dc4b7bf2507120f7378a7b2fde73185e0c325/libraries/AP_Math/crc.cpp#L484-L495)

The native runner accepts up to 255 bytes. The argument above also applies
to the longer lengths supported by the upstream Fletcher signature.

### Checkpoint 006 — matrix operators and a real consumer

The runner compiles four operations from pinned ArduPilot `AP_Math/matrix3.cpp`.
The adapter provides the ABI buffer lengths and copies values into native
objects. The indexed learner receives two flat numeric buffers per call.
It chooses operand ranks, index access patterns, scalar operations and
reductions using 12 training calls and 6 selection calls per operation.
The probe distribution is uniform over the integers from −8 through 8.
This checkpoint runs the indexed search and operator reuse in Python.

| Native operation | Recovered equation |
|---|---|
| Matrix times matrix | op_01(A,B)[i,j] = sum over k of A[i,k] × B[k,j] |
| Matrix times vector | op_02(A,v)[i] = sum over j of A[i,j] × v[j] |
| Transposed matrix times vector | op_03(A,v)[i] = sum over j of A[j,i] × v[j] |
| mulXY | gather(op_02(A,v), [0,1]) |

For the fourth callable the learner tries the previously fitted operators
and fits an output projection. It chose the matrix–vector rule and its
first two components. The pinned implementation spells out two scalar dot
products. The discovered equation captures their behavior.

The signed-basis domain for each input consists of zero and every positive
or negative coordinate unit vector. Exhaustive checks over both operands
matched exactly for all four functions. Independent dense Float32 probes
in [-8,8] tested the first three rules with absolute tolerance 2e-5.
The projection model was also checked exactly on 512 dense integer-valued
examples. These tests cover the native 3×3 shape. The indexed evaluator
uses Float64, so agreement is sensitive to magnitude and native rounding.
The successful shape inference assumes contiguous row-major packing.

```bash
python benchmarks/ardupilot/matrix_input.py --source "$ARDUPILOT_SOURCE" --out new-matrix-run
```

[Search counts, models and verification results](checkpoints/006/results.json)

### Checkpoint 007 — learned vector calls inside quaternion multiplication

```bash
python benchmarks/ardupilot/bilinear_input.py --source "$ARDUPILOT_SOURCE" --out new-bilinear-run
```

The runner compiles upstream `vector3.cpp` and `quaternion.cpp` and repeatedly
calls the native overloads. The fitter gets the callable, two input lengths,
and any previously selected operators. Its prior is a fixed-size bilinear map:
each output component is a weighted sum of products of one left and one right
component. Probing all pairs of unit vectors measures every coefficient.
The fitter searches for exact signed copies of previous operators on
contiguous input and output slices, trying larger bodies first. It checks
the resulting executable equation on 16 separately generated dense integer
pairs. Every accepted model is serialized and restored. Subsequent fitting
can use its body and its dependencies. The run log uses upstream function
labels for readability; these labels are unavailable to the fitter.

The first two callables yielded 3D dot and cross products. The third,
quaternion multiplication, used both definitions. Writing the operands as
(s,u) and (t,v), where s and t are first components, its scalar output is
s t − dot(u,v) and its three remaining outputs are s v + t u + cross(u,v).
The executable model contains seven residual scalar products and two learned
calls. Its fully expanded expression contains sixteen scalar products.

Independent verification exhaustively crossed all inputs with components
in {-1,0,1}, including non-unit quaternions. The two vector operations
each matched exactly on 729 pairs and quaternion multiplication matched on
6,561 pairs. Each also passed 512 dense Float32 input pairs in [-8,8] at
absolute tolerance 3e-5. Native Float32 operations and the learned Float64
evaluator can round differently. These checks establish the reported
finite-domain equivalence and sampled floating-point errors.

The fourth target, quaternion–vector rotation, failed validation. Its
output includes terms quadratic in the quaternion components. The bilinear
prior cannot represent the general rotation overload. This checkpoint uses
source to bind the real functions and a standalone deterministic learner
for the bilinear search. [Per-function results and frozen models](checkpoints/007/results.json)

### Checkpoint 008 — nested calls in quaternion–vector rotation

```bash
OPENBLAS_NUM_THREADS=1 python benchmarks/ardupilot/composition_input.py --source "$ARDUPILOT_SOURCE" --out new-composition-run
```

This experiment retries the failed rotation overload from checkpoint 007.
It loads the three independently fitted bilinear maps from that checkpoint
and compiles the native rotation callable. Starting from contiguous slices
of the two inputs, the search tries shape-compatible learned calls and
scalar multiplication through total degree three. It ranks candidate terms
by correlation with the current residual, refits the selected coefficients
jointly, and checks a sparse sum on fresh calls. It allows 20,000 attempted
compositions and eight terms. Terms giving the same values up to sign on
training probes share a representative. This can discard distinct functions;
exact agreement on fresh probes is still only finite-domain evidence.

The learner receives 96 training calls on integer components in [-3,3].
A fitted model must match 24 further integer probes exactly. The source
adapter supplies the buffer lengths. The search receives neither the native
formula nor a guessed ordering of quaternion components. The runner separately
repeats the search with an empty library, the same training inputs and the
same bounds.

With q = (s,u) and input vector v, the recovered equation simplifies to

```text
c = vector_cross(u, v)
output = v + 2*s*c + 2*vector_cross(u, c)
```

Here vector_cross is the executable map from checkpoint 007. This experiment
uses a deterministic bounded search and sparse regression in Python.
Verification reloads the saved expression and checks every pair of inputs
with components in {-1,0,1}. Two additional sets of 512 Float32 calls use
component ranges [-1,1] and [-8,8]. These include non-unit quaternions and
test the native function as implemented. The learner evaluates in Float64.
The wider range magnifies absolute rounding differences. The ledger records
the number exceeding each specified tolerance.
[Equations, control outcome and errors](checkpoints/008/results.json)

### Checkpoint 009 — learn a state machine from fresh calls

```bash
python benchmarks/ardupilot/order_input.py --source "$ARDUPILOT_SOURCE" --out new-order-run
```

The target is upstream `ModeFilter<int16_t,N>::apply` for N in {3,5} and
every in-range return rank. Each episode constructs a fresh filter so both
the sample buffer and the eviction phase start in their constructor state.
The learner sees only ordered input/output sequences. It submits binary
episodes, groups prefixes by their responses to probe suffixes, and adds
suffixes to distinguish states. A closed, consistent table defines a Mealy
machine: each input symbol produces an output and a next state. Random
challenges refine the table when a prediction fails. The default budget is
10,000 fresh episodes and 128 states per fit. The learner receives neither
buffer width nor return rank.

To apply the binary machine to an ordered sequence, the evaluator runs one
binary stream for each distinct input threshold, testing whether each input
is at least that threshold. The largest threshold whose output bit is one
gives the numeric output. This is an additional hypothesis about how to use
the learned machine. Filters that perform arithmetic need a different model.
The current evaluator processes finite episodes and can take quadratic
time when every sample is distinct.

The runner freezes and restores every machine. It compares every output to
the compiled function on every 12-step binary stream, every 8-step stream
over {-3,1,7}, and 128 random 48-step streams sampled from the int16 range.
The [results](checkpoints/009/results.json) count an entire episode as failed
if any prefix differs.

There is also a source-based all-length check for these eight configurations.
At a fixed threshold, the sorted native buffer consists of zeros followed by
ones. Its occupancy and number of ones determine every rank. Before it fills,
insertion adds one bit and the native readout uses the middle rank. When
full, eviction removes the extreme chosen by the alternating phase, then
insertion adds the new bit. Projecting numeric samples to threshold bits
commutes with each of those operations, including ties. For each rank the
verifier explores the reachable pairs of a learned state and this
source-derived binary reference state, beginning at construction. Agreement
on both outgoing edges of every reachable pair establishes agreement by
induction. The reference is used only after model freeze. Since the
native output is always a stored input, its threshold bits determine its
int16 value exactly. This argument covers finite int16 streams of arbitrary
length from construction. Midstream reset and floating-point inputs have
separate semantics outside this check.
[Upstream filter](https://github.com/ArduPilot/ardupilot/blob/2a3dc4b7bf2507120f7378a7b2fde73185e0c325/libraries/Filter/ModeFilter.cpp)

### Checkpoint 010 — inventory-backed unsigned conversions

```bash
python benchmarks/ardupilot/unsigned_input.py --source "$ARDUPILOT_SOURCE" --inventory ap-index --out new-unsigned-run
```

The batch scans the pinned `AP_Math.h` for unary constexpr functions with
a named uint32_t argument and uint32_t result. It checks each definition
against the source inventory by path, line and body hash, and generates a
native binding for each supported body. The current audit supports a single
unsigned multiplication or quotient involving the argument and a named
positive unsigned constant. This source restriction selects the batch. The
fitter receives only a callable and the word width.

The search fits three families: modular affine maps, integer division by a
constant, and integer division of a constant by the input. For a candidate
of the second kind it queries the first positive quotient by binary search.
It rejects candidates that disagree on the observations, including probes
near powers of two and additional random words. The positive input domain
excludes the zero denominator in frequency-to-period conversions.

The runner reloads the fitted coefficients and compares the output with
the compiled implementation at every integer from 1 through 65,535 and at
2,048 seeded 32-bit inputs per function. For the source audit it obtains
the multiplier or divisor from the compiler, with static assertions on its
unsigned type and range, and compares it with the frozen model. The operand
order distinguishes the two kinds of quotient. Multiplication followed by
conversion to uint32_t gives the low 32 bits even if the native intermediate
is wider. For these six definitions the audit therefore covers all positive
uint32_t inputs. Pairs with identical equations count as separate source
definitions with the same behavior. This batch does not count all source
definitions as distinct algorithms.
[Inventory identities, equations and verification results](checkpoints/010/results.json)

### Checkpoint 011 — two EKF2 covariance operations

```bash
OPENBLAS_NUM_THREADS=1 python benchmarks/ardupilot/covariance_input.py --source "$ARDUPILOT_SOURCE" --inventory ap-index --out new-covariance-run
```

This experiment looks up the two member definitions in the pinned source
inventory, verifies their byte hashes, and compiles their unchanged C++ bodies
with a minimal class providing two 24×24 Float32 matrices and an active index
limit. Calls start with supplied matrices and return the complete updated P.
This isolates the actual method bodies. The harness does not run the EKF
scheduler, its constructor, covariance prediction, or a simulated flight.

The learner receives a callable, the matrix dimension and operand count.
Its grammar combines direct and transposed cell reads with scalar coefficients.
It can choose up to two predicates on the row, column and supplied integer
index to select between linear expressions. It fits on 12 independently
generated calls per method, with asymmetric input matrices, then checks eight
selection calls. No target equation enters the fit. The frozen expressions
both use the block where row and column are at most the active index:

| Member | Inside the active block | Outside |
|---|---|---|
| ForceSymmetry | (P[i,j] + P[j,i]) / 2 | P[i,j] |
| CopyCovariances | nextP[i,j] | P[i,j] |

For every index from 0 through 23, the runner exhaustively tests every
positive coordinate unit matrix in each operand with the other operands
zero. It compares all output cells. It also tests 24 dense Float32 input
sets per index with entries sampled in [-16,16]. Dense comparisons cast the
Float64 prediction back to Float32. An additional all-maximum-finite Float32
case exercises native intermediate overflow. The symmetry model averages
in Float64 and can differ from Float32 addition followed by halving on
extreme inputs. A separate source comparison checks whether the complete
ForceSymmetry body also occurs in EKF3.
[Source identities, learned models and results](checkpoints/011/results.json)

### Checkpoint 012 — recover Float32 execution order

The checkpoint 011 command also runs `refine_float32_update`. This stage
starts with the fitted real-valued equation and queries the same isolated
member body with signed zeros, subnormals, and large finite operands. It
compares output bits. Candidate programs try a sum of individually scaled
reads or a single multiplication after adding equally weighted reads.
The active region can exclude one index predicate. A unit coefficient
copies the input directly. Sixteen calls choose the first surviving
program and sixteen fresh calls check it. The query logs store input and
output Float32 bit patterns as unsigned integers.

For ForceSymmetry the chosen rule copies diagonal and inactive cells.
At each active off-diagonal cell it adds the two transposed entries in
Float32, then multiplies the rounded sum by 0.5 in Float32.
CopyCovariances selects a direct read for both regions. These programs
preserve the signs of copied zeros. Finite operands can produce an infinite
output when their intermediate sum overflows. Checkpoint 011's Float64
model and its counterexample remain in the runner for comparison.

Each restored model was compared with native output bit for bit on 576
matrices of random finite Float32 encodings. Another 4,704 calls per method
covered every ordered pair from 14 boundary encodings arranged across
the two triangles, at each active limit from 0 through 23. The separate
all-maximum test replays the original failure. Both models passed all three
checks. The EKF2 source loop visits each off-diagonal pair once and writes
the computed average to both cells. Computing that same ordered pair of
arithmetic operations independently for each orientation produces the same
result for finite operands under the tested IEEE round-to-nearest mode.
The scope is the pinned Float32 member bodies and finite input cells;
NaN payloads, alternate rounding modes and the full estimator are outside
this experiment. [Verification and frozen Float32 models](checkpoints/012/results.json)

### Checkpoint 013 — cumulative coverage and transfer to two byte-step functions

```bash
python benchmarks/ardupilot/step_input.py --source "$ARDUPILOT_SOURCE" --out new-step-run
python benchmarks/ardupilot/coverage_ledger.py --inventory ap-index --catalog benchmarks/ardupilot/checkpoints/013/catalog.json --out new-ledger
```

The frozen checkpoint 005 buffer models expose a transition from an unsigned
state and one byte to the next state. The runner tries every library entry
with the target's result width. It selects on 64 seeded state/byte pairs
from the compiled scalar function. Distinct labels with identical transition
coefficients share one candidate. The selected model is then checked against
the native function on **every** representable state and byte. The XMODEM
and CCITT entries have identical transitions here, so the experiment
identifies their shared behavior while leaving both labels in the result.
[Native step results](checkpoints/013/steps.json)

The cumulative catalog links each reviewed checkpoint observation to the
pinned path, line, and definition hash. The ledger builder verifies the
inventory revision, evidence file hashes and record locations. It emits one
row per indexed definition, including previously unassessed definitions.
Rows retain all linked observations. For example, the failed wide-range
rotation test remains visible alongside successful finite-domain tests.
A source-only comparison has its own status. The summary counts a definition
once when multiple parameter settings, model families, or checkpoints cover it.
The resulting totals describe indexed definitions, and their domains vary.
They do not estimate the proportion of ArduPilot algorithms recovered.

To extend the ledger, add a reviewed catalog with the same source revision
and pass another `--catalog` argument. Record both failures and successful
domains. A changed evidence file or unresolved source identity fails the join.
[Evidence catalog](checkpoints/013/catalog.json) · [Counts by source area](checkpoints/013/summary.json)

### Checkpoint 014 — certify learned quaternion equations and recover native rounding

```bash
python benchmarks/ardupilot/quaternion_schedule.py --source "$ARDUPILOT_SOURCE" --inventory ap-index --out new-quaternion-audit
python benchmarks/ardupilot/coverage_ledger.py --inventory ap-index --catalog benchmarks/ardupilot/checkpoints/013/catalog.json --catalog benchmarks/ardupilot/checkpoints/014/catalog.json --out new-ledger
```

The behavioral models remain the frozen checkpoint 007 quaternion product
and checkpoint 008 quaternion–vector rotation. Their display equations use
the learned dot and cross products. This source-assisted evaluation step
addresses the Float32 rounding mismatch recorded for rotation.

The auditor checks the pinned C++ definition's hash, then reads its syntax
tree to build an ordered list of scalar additions, subtractions and
multiplications. A register holds each intermediate result, including
locals updated by compound assignment. The adapter supplies the argument
and field layout and handles the straight-line subset present in these
two definitions. Each operation rounds to Float32. The original operator
discovery received only live numerical calls; the arithmetic schedule
comes from source.

Before recording a schedule, the auditor expands the learned expression,
including nested learned calls, into polynomials over symbolic inputs.
It substitutes exact rational values for the saved coefficients and
checks that subtracting each scheduled coordinate expression gives the
zero polynomial. This proves identity in real arithmetic for these programs.
A separate bit comparison tests execution order against native code compiled
with floating-point contraction disabled. It reuses seed 267 and both
component ranges from the earlier experiment.

For rotation, the original model exceeded absolute error 3e-5 on 266 of
512 input pairs in [-8,8]. The scheduled evaluator matched every output
bit on those same calls. Across quaternion product and rotation, all
2,048 sampled calls matched bit for bit. The checks cover the pinned build
and the recorded finite inputs. The audit adds precision evidence for two
existing definitions, and the earlier mismatch remains in the coverage ledger.
[Arithmetic schedules and replay results](checkpoints/014/results.json)

### Checkpoint 015 — recover the Earth-rate vector from latitude

```bash
OPENBLAS_NUM_THREADS=1 python benchmarks/ardupilot/earth_rate_input.py --source "$ARDUPILOT_SOURCE" --inventory ap-index --out new-earth-rate-run
```

The harness verifies the inventory hashes of the EKF2 and EKF3
`calcEarthRateNED` definitions and compiles the exact member bodies separately.
Each isolated class uses the pinned math header and its own upstream rate
constant. The two native callables accept latitude in signed integer units
of 10⁻⁷ degree and preserve all three native angular velocity components in a Float64 output buffer.

Only the EKF2 callable supplies fitting data. The learner uses 96 random
training latitudes and 48 independent selection latitudes between the poles.
Its prior allows a constant, cosine, and sine in each coordinate and one
unknown shared angular frequency. It fits the frequency numerically, then
retains the smallest coordinate-wise term sets passing the specified
absolute tolerance. Neither the physical rate nor the conversion from
latitude to phase enters the fitter. This is a separate numerical backend.
An affine control fits the same training queries.

The frozen model evaluates approximately to (A cos φ, 0, −A sin φ), with
A ≈ 7.2921×10⁻⁵ rad/s and φ ≈ 1.57079636 × latitude / 900000000.
The full-precision fitted amplitudes for north and down are saved separately.
Both native functions were checked at every hundredth of a degree from
−90 through +90 inclusive and at 4,096 additional integer latitudes.
The result records worst component error in rad/s, the native scalar
precision, and counts above the preselected 2×10⁻¹¹ rad/s tolerance.
These are isolated member calls. Agreement of this observable alone
does not distinguish the two estimator versions.
[Models and comparison](checkpoints/015/results.json)

### Checkpoint 016 — learn products across three angular inputs

```bash
OPENBLAS_NUM_THREADS=1 python benchmarks/ardupilot/euler_input.py --source "$ARDUPILOT_SOURCE" --inventory ap-index --out new-euler-run
```

The benchmark compiles the pinned matrix and quaternion translation units.
Its adapters pass three Float32 angles to the real constructors and flatten
the resulting matrix in row-major order or quaternion in scalar-first order.
Three functions are fitted independently. A fourth, the vector-input
quaternion overload, receives the scalar-overload model without fitting.

The learner receives a callable and angle bounds. It first varies each input
while holding its companions fixed at random values (48 probes per axis).
It estimates that axis's angular frequency from the outputs. On 160 joint
probes, it fits products that select one of 1, cosine or sine per axis, removes
terms while complete training outputs stay within tolerance, and tries integer
coefficients under the same rule. A further 64 calls check the selected
model. This family assumes one shared frequency per axis across output
coordinates. A single slice can miss a frequency if the other inputs suppress
that axis. Search covers up to four inputs and an angular frequency bounded
by four radians per input unit by default.

The reported equations use the argument names roll, pitch and yaw for
display. No Euler identities, angle divisors or coefficient guesses are
passed to the fitter. The two matrix functions recovered distinct products
at frequency approximately 1. Quaternion multiplication of the three
elementary rotations yielded frequency approximately 0.5 on each axis.
For example the learned scalar quaternion coordinate is the sum of the
three-cosine product and the three-sine product of the half angles.

Verification compares every output component for all 4,913 combinations
of 17 Float32 angle values spanning [-π,π], then 1,024 independent
Float32 input triples per binding. The acceptance rule is a maximum
component error of 5e-7. [Readable equations and frozen models](checkpoints/016/results.json)

### Checkpoint 036 — real EKF2 SITL velocity rollout

We reloaded the existing frozen vertical-velocity increment model from the
ArduCopter 4.5.7 experiment and evaluated flight 2, the held-out flight.
Only primary EKF2 (NKF1), IMU, barometer and GPS records enter this replay.
Observed down velocity initializes each of three contiguous eligible
segments (30.9, 12.4 and 39.4 s). Thereafter the model integrates its own
velocity using logged IMU acceleration and elapsed time. Supplying observed
velocity at each previous epoch reproduces the previous test RMSE of
0.00394 m/s. Free rollout gives 0.383 m/s RMSE over 827 steps and a peak
error of 0.741 m/s. Holding velocity constant from each segment start gives
1.823 m/s RMSE. This evaluates one output on one simulated flight running
the native estimator. It adds zero source definitions to the ledger.

```sh
PYTHONPATH=. python benchmarks/ardupilot/ekf2_velocity_replay.py logs/flight2.BIN EKF2 velocity.json
```

[Measurements and exact input hashes](checkpoints/036/velocity.json)

### Checkpoint 037 — direct calls to EKF2's filtered barometer offset update

This probe compiles the pinned member body and its upstream clamp helper
after checking both against inventory hashes. A minimal C++ object supplies
the three fields read by the member. The SITL board configuration here has
64-bit ftype. Internal error reporting for NaNs is disabled; every test input
is finite. This is an isolated member test, independent of vehicle simulation.

The generic fitter tries an affine output or a clipped affine correction
around zero or one of the inputs. It estimates the slopes on nested central
subsets and the limits from training residuals. A preselected absolute
tolerance of 3e-6 is used for verification. On 512 numerical training
calls and 192 selection calls it chose the previous offset as baseline.
The learned correction is approximately 0.1 times the sum of barometric
height and down position minus 0.1 times the old offset, clipped to
[-0.5,0.5]. There were zero failures on the complete 33³ integer grid,
8,192 fresh random inputs, and 32 free rollouts of 128 updates each.
The unconstrained affine control had worst random error 0.854. These
checks cover the offset update used when switching height sources.
Measurement selection, covariance fusion, and full-filter behavior remain open.

```sh
PYTHONPATH=. python benchmarks/ardupilot/baro_offset_input.py --source "$ARDUPILOT_SOURCE" --inventory ap-index --out baro-offset-run
```

[Source identity, fitted coefficients and results](checkpoints/037/results.json)

### Checkpoint 038 — origin height and its uncertainty on an accepted update

The probe compiles the pinned `NavEKF2_core::correctEkfOriginHeight()`
body and upstream clamp helper. It supplies the member fields directly.
Elapsed time is 200 ms, barometric height mode is active, GPS accuracy is
good, and training positions and GPS heights are small enough for the
innovation to pass the gate. The oracle returns the new reference height,
variance and timestamp. Recovery is scored on the first two outputs.

An initial attempt to fit the next variance directly failed its test on
4,096 of 4,096 calls. Fitting increments in both state coordinates instead
allowed the same generic rational family (degree at most two) to recover
the update. The estimator tried numerator and denominator monomials in
all six numerical inputs. It fitted coefficients on 512 calls and selected
on 128 calls. The frozen model passed all 4,096 fresh calls (seed 13802)
and 32 free rollouts of 64 updates at absolute tolerance 1e-8 in each
coordinate. GPS disabled, a rejected innovation, and 800 ms cadence each
produced 128 failures in 128 calls. The source definition receives one
sampled-domain entry with all three mismatches retained. Five scoped tests
passed. [Measurements and coefficients](checkpoints/038/results.json)

```sh
PYTHONPATH=. python benchmarks/ardupilot/origin_height_input.py \
  --source "$ARDUPILOT_SOURCE" --inventory ap-index --out origin-run
```

### Checkpoint 039 — mode changes and gating in the native origin-height update

This source-assisted experiment separates variance prediction, measurement
acceptance and correction. The decomposition, quadratic gate feature family,
horizontal speed-squared input and floating-point evaluation order were
chosen with source access. Numerical calls identify the mode-specific
timestamp behavior, process-noise values, gate coefficients and rational
corrections. Each active mode has a lookup table for millisecond intervals
0 through 1600, with the last entry held for longer intervals. This
table representation has a finite tested domain and carries a storage cost.
The generic learner has no dependency on this adapter.

Calibration consumed 13,449 native calls. The pilot's fitted gate failed
at equality for both signs. The revised fitter rounds coefficients to
integers only if they reproduce the calibration edges within 1e-10;
it uses the native division order when the fitted weights share a factor.
The pilot failure is preserved in the ledger.

The final model passed 4,096 fresh random calls and 32 independent 128-step
episodes across the five defined source modes. Initial variance ranged from
0.1 to 4, accuracy 0.5 to 2, down-position variance 1 to 4, signed heights
from -12 to 12, and horizontal velocity components from -6 to 6. Elapsed
intervals ranged from 0 to 5000 ms; episodes include source switches and
uint32 timestamp wrap. Height and variance tolerance was 1e-8. Timestamp
and acceptance had to agree exactly. Acceptance was observed by comparing
outgoing variance against the same call with GPS disabled on positive
variance inputs. All 30 prescribed zero-elapsed-time threshold probes also
passed. Sixty-four repeated native calls were deterministic. Recompiling and
loading the frozen model in a fresh process reproduced all final audit
measurements. The checkpoint 038 report reproduced byte for byte.

```sh
PYTHONPATH=. python benchmarks/ardupilot/origin_height_modes.py --source "$ARDUPILOT_SOURCE" --inventory ap-index --out mode-run
PYTHONPATH=. python benchmarks/ardupilot/origin_height_modes.py --source "$ARDUPILOT_SOURCE" --inventory ap-index --out mode-replay --frozen mode-run/model.json
```

[Final measurements](checkpoints/039/results.json) · [Pilot counterexample](checkpoints/039/pilot.json)
