# Compass arrivals through the initial EKF2 yaw reset

The two trajectories now receive the same timestamped, numeric compass arrivals.
Each runs its own admission logic and delay buffer. Each trajectory uses its
selected field vector to execute the frozen heading model and rotation from
checkpoint 058. The evaluator calls native EKF2 code and its actual observation
ring. Application code and DAL inputs are confined to the benchmark.

## Reader reconstruction

A calibration probe applies a known three-axis input at different update
intervals and recall ages. Binary search identifies a minimum interval of
70,001 microseconds and an exclusive recall age of 100 milliseconds. A unit
input yields the multiplier 0.0010000000474974513. The evaluator supplies
the threshold families, gate logic and FIFO architecture. The searched
heading and previously selected quaternion composition are reused as frozen
functions. This experiment identifies three reader parameters and tests their
use in navigation. It adds no newly invented symbolic operator.

On 8,192 held-out frames the reader admitted 2,235 observations and recalled
960. All 14 outputs agreed exactly, including sensor failure, update and
read times, bias reset, field consistency, and the selected time and vector.
Taking the newest buffered sample on a recall request gave 1,450 different
selection outcomes. The challenge includes clock wrap, missing and unhealthy
samples, integer offset changes, sensor unavailability and capacities of one
through eight. The compass count is one, with offset learning disabled and
no sideslip-aided timeout. Offset changes are tested separately in the reader;
bias and variance reset side effects are outside the coupled navigation trial.
[Reader model and counts](reader.json)

## Coupled result

Across 24 episodes and 9,216 navigation frames, the readers agreed on all
1,096 recalls. Both trajectories used their own recalled field at the first
eligible yaw reset (frames 21–33), lost aiding and regained aiding in every
episode. All numerical groups were within the 1e-9 absolute tolerance. The
peak error was 2.14e-10 in the output observer. The table gives episode zero.

| Output | Native | Fitted |
|---|---:|---:|
| Reset frame | 22 | 22 |
| Selected measurement timestamp (ms) | 310180 | 310180 |
| Yaw change (rad) | 1.3782720557708106 | 1.3782720557709327 |

The reader state depends only on the arrival stream and fixed settings in
this domain, so the evaluator computes both packet streams before navigation.
Post-alignment magnetic measurement fusion is still open. Sampled coverage
reaches 40/222 definitions (18.02%). [All trajectories](navigation.json)

## Reproduction

From the repository root with the pinned upstream checkout and inventory:

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/mag_arrivals.py "$source_dir" "$inventory_dir" /tmp/mag059
python benchmarks/ardupilot/navigation_cycles.py "$source_dir" "$inventory_dir" /tmp/nav059 --seed 5902 --compass-arrivals
```

Repeat both commands with `--replay` to compare fresh output against the
saved records. Navigation uses the checkpoint's fitted reader parameters.

## What caused the previous nine failures

On checkpoint 058's original seed 5804 we ran seven diagnostic interventions.
Each replaces exactly one fitted stage with native code on the fitted
trajectory's own inputs and history. Only the independent native GPS reader
cleared the nine failing frames. Using the native controller, propagation,
covariance, heading, observation fusion or output observer individually left
all nine failures in place.

The earlier receiver estimated the local Earth-rotation vector with a harmonic
model of latitude. We kept the inferred sinusoidal channels and tested input
conversion in float32 before calculating phase in float64. The generic
refinement tests 16 decimal unit scales, estimates phase slope from numerical
training queries, and selects against the original harmonic model on separate
observations. At 4,096 fresh latitudes, peak component error fell from
9.52e-12 to zero. The fitted conversion used a float32 input multiplier
of 1.0000000116860974e-7 and a float64 angular scale of 0.017453292519943295.
[Selected model and query counts](earth.json)

| Navigation experiment, 9,216 frames each | Frames over 1e-9 | Largest absolute discrepancy |
|---|---:|---:|
| Previous receiver, original seed 5804 | 9 | 1.0422e-9 |
| Refined receiver, same inputs and seed 5804 | 0 | 6.43e-12 |
| Previous receiver, compass arrivals seed 5902 | 0 | 2.14e-10 |
| Refined receiver, identical compass arrivals seed 5902 | 0 | 4.73e-12 |
| Refined receiver, fresh compass arrivals seed 5904 | 0 | 6.60e-12 |

All three refined runs used fitted stages throughout. Seed 5904 was reserved
for the final check. The refinement is a precision correction to an already
counted member. [Intervention results and full report hashes](attribution.json)

To reproduce the attribution and the independent final test:

```sh
python benchmarks/ardupilot/earth_rate_precision.py "$source_dir" "$inventory_dir" /tmp/earth059
for stage in receiver controller covariance heading propagation fusion observer; do
  python benchmarks/ardupilot/navigation_cycles.py "$source_dir" "$inventory_dir" "/tmp/diag059-$stage" --seed 5804 --magnetic-heading --reference-stage "$stage"
done
python benchmarks/ardupilot/navigation_cycles.py "$source_dir" "$inventory_dir" /tmp/precision059-5804 --seed 5804 --magnetic-heading --rounded-phase
for seed in 5902 5904; do
  python benchmarks/ardupilot/navigation_cycles.py "$source_dir" "$inventory_dir" "/tmp/precision059-$seed" --seed "$seed" --compass-arrivals --rounded-phase
done
```

Diagnostic runs exceeding tolerance write their report and exit 1.
