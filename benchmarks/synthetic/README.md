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
