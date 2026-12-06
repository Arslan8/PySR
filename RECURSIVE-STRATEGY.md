# Recursive operator discovery

The objective of this branch is to learn equations that a second search can
use as functions. A scalar target can start with ordinary numerical
observations. When a callable is available, an evaluator can choose inputs,
run it repeatedly, and record outputs. For stateful code the evaluator also
defines the initial state, the state visible at each call, and the order of
calls. These choices determine what behavior the resulting model can claim.

## How the scalar search works today

1. Run a bounded, serial PySR search from the configured primitives. Archive
   promising expression trees from the Pareto front and final populations.
2. Mine subtrees across the archive. Replace feature references with formal
   arguments, preserving operand order and repeated bindings. Reuse across
   distinct bindings and savings in expression size nominate candidates.
3. Register a small provisional batch. Definitions have immutable bodies and
   stable identifiers; a later definition can call an earlier one. The next
   round starts a fresh PySR population with the primitives, active learned
   operators and compatible expression guesses. Search can change a call's
   arguments. Every round draws from the same overall iteration budget.
4. Select on complete predictions against separate validation observations.
   The scalar score adds normalized prediction error to a complexity penalty
   for the expression and each transitively used definition, charged once.
   Retire unused proposals and preserve definitions needed by archived models.
5. Freeze the model and library before testing. Report the compressed size,
   full description length, expanded primitive size, evaluation count and
   elapsed time. For stateful behavior, compare one-step predictions and
   rollouts in which the model carries its own state.

A concrete recipient search returned `g(x3,x2) * g(x0,x1)` after a related
numerical task discovered `g(a,b) = a*a + b*b`. Its linear control dropped
the hint. The same fit API accepts an empty hint list. [Transfer experiment](benchmarks/synthetic/checkpoints/035/results.json)

## Where model-family assumptions enter

The staged driver performs symbolic operator discovery. The package also
has specialized numerical estimators for bounded families such as affine
recurrences, clipped updates and rational maps. They can recover coefficients,
operands or lag structure from relatively few calls. Each benchmark records
which family was supplied and which parts were inferred. An operand discovered
by one estimator can be offered to a later symbolic search as a provisional
function, with primitive-only search still available.

Application source, native bindings, field names, test domains and reference
outputs belong in the external evaluator. Source access helps identify the
actual code called, the interface to expose and the branches a test covers.
An evaluator can supply optional search hints; paired comparisons record
their effect. No application checkout, simulation log, symbol name, or
reference implementation is required by the installed learner.

## What counts as recovery

Specify the input and state domain, precision, tolerance and outputs before
testing. Record whether the evidence is a source comparison, exhaustive
agreement on a finite domain, or sampled agreement. Preserve failing inputs
and failed rollouts. Count distinct source definitions once, even when
different operating modes have different outcomes. A match for one observable
or one branch supports a claim about that observable or branch. Full-estimator
recovery needs evidence on coupled state, covariance, gates, resets and
mode transitions over time.

[Implementation and API](docs/src/recursive-discovery.md) · [Current EKF2 evidence and next 24 hours](benchmarks/ardupilot/EKF2-NEXT-DAY.md)
