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
