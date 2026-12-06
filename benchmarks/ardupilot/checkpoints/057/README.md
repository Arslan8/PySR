# GPS aiding loss and return

The complete native EKF2 mode controller now runs on both sides of GPS loss.
Its fitted counterpart carries the mode, last accepted updates, timeouts,
last known position, reset history and observer states across calls. Both
execute the previous checkpoint's horizontal reset when the mode changes.

## What the numerical probes recovered

Perturbing one of six native pass clocks at a time identified all six as
sources of attitude aiding. Position depended on GPS position, beacon and
external position. Velocity depended on GPS velocity, flow and airspeed.
Changing elapsed time one millisecond at a time identified 500 ms as the
first stale range age in the position-loss test and 5,001 ms as the first
flow timeout in relative mode. The model family, grouping by elapsed age
and the controller's surrounding state updates use source-guided wiring.
[Measured parameters](model.json)

Across 32 episodes with independently carried clock and reset state, native
and fitted controllers agreed on all 4,096 calls. Each episode left absolute
aiding and reacquired it. Inferring the mode directly from fix availability
gave 2,340 wrong frames. This first experiment supplies pass events and
flow availability. [Transitions and tolerance checks](results.json)

A wider probe exposed one error in 8,192 calls near a 32-bit clock wrap.
Scaling elapsed time before multiplying the velocity changed the reset by
7.45e-9. The new caller supplies velocity per millisecond and elapsed
milliseconds to the same searched position equation. This preserves the
native multiplication order. The failing seed and 8,192 calls on a fresh
seed then passed the original 1e-9 tolerance. Checkpoint 056 retains its
original calling convention. [Original failure](initial.json)

## Tilt before entry

The oracle calls the complete native tilt-alignment and compass-selection
members. The search sees the previous filtered error, the Euclidean length
of the three-component correction and the IMU interval. The vector length
and the input interface are supplied. Compass selection and request flags
are fitted separately by finite-domain probes. The measured tilt threshold
is the single-precision representation of 0.005, with a strict comparison.

| Search | Selected filtered error | Held-out maximum error |
|---|---|---:|
| Staged with primitives | previous + interval × (length − previous) | 2.23e-16 or less |
| Recursive | previous + interval × (length − previous) | 2.23e-16 or less |

Each model matched all discrete outputs on 4,096 numerical calls. Neither
selected an invented call. The recursive model's tree executes before the
mode controller in each coupled frame. [Models, finite-domain tables and budgets](attitude.json)

## Covariance across a dropout

In the first 24-episode trial, episode 22 crossed the 1e-9 absolute limit
for vertical position variance. Inspecting the adapter also exposed a fixed
aiding mode in covariance prediction. The revised adapter passes the live
mode into the complete native member. A dense prior identified three gyro
scale covariance directions cleared in unaided mode. Correcting the mode
alone left 63 failing frames. [Fixed-mode trial](covariance-fixed-mode.json) ·
[Mode-aware trial](covariance-mode.json)

The previous congruence model's fitted state-transition coefficients were
close to small rational numbers. A new selection experiment compared the
original coefficients with four maximum-denominator settings on 256 native
covariance calls with elevated vertical uncertainty. Denominator two gave
the lowest error, tied with four and eight. On 256 separate calls, the
worst error dropped from 1.22e-9 to 1.34e-15 or less. The new coefficient
file is local to this checkpoint. [Precision experiment](precision.json)

## Independent navigation trajectories

On the original failure seed, all 9,216 frames passed after using the selected
coefficients. On a fresh seed each side again advanced its own receiver,
fusion, clocks, tilt state, covariance, navigation state and observer. All
9,216 frames passed the same absolute tolerance. The native fusion accepted
523 velocity or position groups and rejected 151. Decisions from each side
updated its own clocks for subsequent loss tests. This experiment supplies
raw numerical GPS arrivals and never supplies a pass event. The simpler
fix-only control disagreed on 3,092 frames.
[Regression run](navigation-regression.json) · [Fresh run](navigation.json)

| Mode transitions in 24 fresh episodes | Native | Fitted |
|---|---:|---:|
| From unaided to absolute GPS aiding (includes initial starts) | 45 | 45 |
| From absolute aiding to unaided | 44 | 44 |
| Episodes reacquiring at least once after losing aiding | 20 | 20 |

The other four episodes each had 18 GPS opportunities after loss at which
the gyro calibration check prevented entry. After 506 warmup updates, tilt
latched at frame 21. The heading-service acknowledgment arrived at frame 33.
In episode 0 both controllers first entered GPS aiding at frame 40, left at
83, returned at 152 and left again at 275. Across the fresh run, maximum
absolute differences were 1.42e-10 for the delayed state, 1.11e-10 for
covariance, 1.45e-10 for output history and 4.81e-10 for observer memory.
The recorded preliminary trials include the [aligned-start run](navigation-initial.json)
and the [first twelve tilt-start episodes](navigation-first12.json).

Sampled EKF2 definition coverage reaches **31/222 (13.96%)**. The tilt
alignment and compass-use members are newly counted. Additional evidence
for the mode controller extends the domain of its previous count.
[Source identities and evidence](catalog.json)

## Replay

From the repository root, with the pinned source and inventory:

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/aiding_cycles.py "$source_dir" "$inventory_dir" /tmp/cycles057-final
python benchmarks/ardupilot/attitude_readiness.py "$source_dir" "$inventory_dir" /tmp/att057
python benchmarks/ardupilot/covariance_precision.py "$source_dir" "$inventory_dir" /tmp/precision057
python benchmarks/ardupilot/navigation_cycles.py "$source_dir" "$inventory_dir" /tmp/nav057-frozen
```

Repeat each command with `--replay` to compare a fresh process against the
saved verdict. The coupled run consumes the committed selection and fitted
controller. Its numeric receiver, IMU increments, barometer heights, short
timeout configurations and initialized filter state define the test domain.
The harness schedules one controller, prediction and output update per
10 ms frame. Horizontal GPS fusion runs on recalled packets in absolute
mode. The bounded fusion adapter reports pass events; the harness stamps
each accepted group at the current time. It omits other sources of fusion
while unaided. Heading-reset acknowledgment comes from the harness after
a request. Native yaw estimation, full sensor scheduling and full filter
bootstrap remain open.
