# From measured startup tilt to GPS aiding

Two ground episodes began with fresh IMU buffers, a nonlevel acceleration
vector, and zero GPS and tilt warmup calls. Each trajectory used its own
startup result. Native and fitted readiness first occurred on the same
zero-based call indices, 8 and 4. Both reached tilt alignment at frame 528,
entered GPS aiding at 31.20 and 31.36 seconds, and reacquired it twice per
episode. All 12,768 navigation frames agreed within 1e-9. Times start at
the first navigation frame. A separate episode with warmed GPS and tilt
readers entered aiding at 26.24 seconds. The seeds differ, so this timing
difference cannot isolate a warmup effect. [Cold trajectories](cold-navigation.json) ·
[Warmed trajectory](navigation.json)

Both original navigation commands exited 1 on a branch-coverage check.
Every attempted yaw update was applied on the tested ground inputs (782 in
the warmed trial and 1,440 across the cold episodes, per lane). The runner
also requires a skipped update. The numerical-agreement and GPS-transition
checks passed. The follow-up supplies the yaw service's in-flight flag in
the tail and reverses the first two magnetic field components for 24 input
frames. This intervention exercises a specific gate using the same startup
and arrivals as the cold run. Both lanes skipped 7 and applied 1,433 updates.
All 12,768 frames met tolerance and the runner exited successfully.
[Matched yaw intervention](yaw-challenge.json)

## Native interface and evidence

The evaluator compiles the pinned bodies of `InitialiseFilterBootstrap`,
`StoreOutputReset`, the single-IMU reader and its buffer implementation.
The bootstrap calls the native reader on every input. Once initialized it
waits for the downsampled buffer to fill. Each frozen fitted lane runs its
own IMU schedule and angle expressions. In 48 fresh episodes of 96 calls
and ring depths 2, 4 and 13, the emission, fill, initialization and readiness
flags matched exactly. Advancing on every input gave 464 wrong readiness
decisions. Peak error in the reset outputs and history was 2.23e-16 or less.
The acceleration cutoff measured on a single float32 axis was the float32
encoding of 0.001. [All episodes and boundary inputs](startup.json)

This tests one non-fixed-wing lane. The harness supplies numeric results
of position, velocity and height reset services. It starts with a fresh
object, resets the IMU ring, and omits other initialization, GPS, barometer,
compass, earth-rate and covariance side effects inside bootstrap. Navigation
uses the earlier covariance model separately. The handoff transfers attitude,
position, velocity, complementary vertical state and output history. Subsequent
navigation uses 100 Hz supplied increments. It does not yet inherit the
bootstrap reader's delayed IMU packets or exercise the full flight scheduler.

The independent history probe randomized the entire previous output history
and current state. One numerical routing probe identified the source slot for
each output. All 4,096 fresh calls across six ring depths agreed exactly.
This adds one complete member, `StoreOutputReset`, to sampled coverage:
**44/222 (19.82%)**. The partial bootstrap interface receives no member credit.
[Reset routing](history.json) · [Ledger](catalog.json)

## Primitive and recursive output

Each search used 384 training rows, 128 selection rows, four rounds and 80
total iterations. The 1,024 holdout accelerations were newly generated.
The external evaluator extracted Euler angle labels from the returned
quaternion and supplied x, y, z and a fourth feature h = hypot(y,z).
The quaternion reconstruction uses the conventional zero-yaw Euler map.

| Angle | Staged primitives | Recursive search | Peak holdout angle error, both |
|---|---|---|---:|
| Roll | atan2(−2.1847667738255776 y, −2.1847667738255776 z) | atan2(−0.9208417653174378 y, −0.9208417653174378 z) | 3.78e-15 |
| Pitch | atan2(x,h) | atan2(x,h) | 1.78e-15 |

Both recursive searches registered provisional operators. Neither selected
a learned call in its final equation. The fitted constants in the roll
expressions scale both coordinates by the same factor. [Four saved searches with complete trial histories](searches.zip)

The equations failed six of 14 targeted pole cases. Four produced invalid
rolls because the search primitive rejects atan2(0,0). In two others the
pitch expression differed from the native computation enough to exceed
1e-9 in the quaternion. A separate source-guided trial tested evaluation
order, normalization and signed-zero handling. The initial left-associated
sum failed 34/4,096. Including a right-associated sum selected division by
sqrt(x² + (y² + z²)), signed atan2 and asin of normalized x. It passed
4,096 fresh pole-heavy inputs, with peak quaternion error 2.23e-16 or less.
This refinement is a separate numerical hypothesis test. The coupled runs
above use the original symbolic fits. [Precision trials](precision.json)

## Replay

From the repository root, with the pinned source and inventory:

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
b=benchmarks/ardupilot
python "$b/bootstrap_history.py" "$source_dir" "$inventory_dir" /tmp/hist062
mkdir -p /tmp/angles062
unzip -o "$b/checkpoints/062/searches.zip" -d /tmp/angles062
cp "$b/checkpoints/062/startup.json" /tmp/angles062/results.json
python "$b/bootstrap.py" "$source_dir" "$inventory_dir" /tmp/angles062 --replay
python "$b/bootstrap_precision.py" "$source_dir" "$inventory_dir" /tmp/precision062
python "$b/navigation_cycles.py" "$source_dir" "$inventory_dir" /tmp/cold062 \
  --bootstrap --cold-readers --compass-arrivals --rounded-phase --yaw-fusion \
  --initial-covariance --default-gyro-noise --ground-frames 6000 --episodes 2 --seed 6216
```

Run the angle benchmark with an empty output directory and omit `--replay`
to refit. Add `--yaw-gate-challenge` to the cold command for the matched
yaw intervention. For the warmed comparison omit `--cold-readers` and use one episode
with seed 6215.
