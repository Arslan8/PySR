# From GPS aiding entry to the next navigation estimates

Checkpoint 055 stopped when the unaided mode decision chose GPS. Here the
complete pinned C++ `setAidingMode()` calls its native gyro calibration,
velocity reset and position reset. The fitted trajectory runs a searched
readiness predicate and a searched position equation. Native and fitted
reset states then seed independent fast IMU trajectories.

## What changed on the entry frame

On episode 0 both controllers entered absolute aiding at frame 69. The latest
GPS message had just arrived. These are local navigation values after both
resets, rounded here. [Full-precision outputs for all episodes](coupled.json)

| Output | Native EKF2 | Fitted |
|---|---:|---:|
| North velocity (m/s) | -2.725459 | -2.725459 |
| East velocity (m/s) | 3.474536 | 3.474536 |
| North position (m) | 1.447145 | 1.447145 |
| East position (m) | 2.700015 | 2.700015 |

The two-stage test used 48 independent cold receiver histories, with moving
fixes and variable packet delay in half. It compared 3,014 calls up to and
including first absolute aiding. Every mode, reset jump, timeout, timestamp,
bias-learning flag, state, covariance and observed history entry agreed.
Skipping the reset changed all 48 episodes. Using the delayed packet where
the reset takes the newest one changed 9 episodes.

Each trajectory carried its own reset velocity and position, full 24 by 24
covariance, current and delayed outputs, four stored outputs and origin
earth rate into 96 subsequent IMU frames. Across 4,608 frames and 1,597
filter updates the maximum difference in current output and observer memory
was 2.27e-11. All five groups passed the 1e-9 tolerance. After entry, the
IMU stream is numerical and measurement requests and variances are supplied
to the fusion stage. The downsampling buffer starts a new stream. This trial
does not run the production scheduler continuously across the boundary.

## Learned equations and assumptions

| Search on native fresh-GPS resets | Selected per-axis reset position | Max error on 1,024 test calls |
|---|---|---:|
| Staged, discovery disabled | position + elapsed seconds × velocity | 0 |
| Recursive, discovery enabled | position + elapsed seconds × velocity | 0 |

The experiment supplies the candidate columns and converts the difference
between the two single-precision millisecond clocks to seconds with a gain
measured from native calls. Both searches received three rounds and 30
iterations, and neither selected a learned call. At entry the fitted caller
executes the recursive run's tree on both horizontal axes after applying
the previous checkpoint's antenna correction. One seed and shared Julia
startup preclude a performance conclusion. [Trees and budgets](search.json)

Perturbing the four observation ages independently identified 250 ms as the
first stale age for each source. With no usable horizontal velocity source,
the measured fallback variance was 625. The isolated reset comparison covered
4,096 prior states, positive-semidefinite covariances, all three incoming
modes, receiver and accelerometer lever arms, alternative velocity and
position sources, time rollover and values at 249/250/251 ms. The largest
covariance difference was 8.89e-16. External-navigation position offsets
are disabled in this build. [Calibration](model.json) · [Isolated verdict](results.json)

The gyro candidate uses a source-guided family: a threshold proportional
to squared update interval, evaluated on all three bias variances with a
compass or horizontal components after rotation without one. The threshold
scale was fitted from Boolean native calls. Results matched on 4,096 random
calls and 18 probes immediately below, at and above the boundary. During
coupled entry the covariance is prescribed before aiding, tilt and yaw
readiness are externally scheduled, and short-circuit evaluation can retain
the previous gyro-learning flag. Source priority, state layout, covariance
clearing and observer wiring are source-guided. The generic learner has no
ArduPilot dependency.

## Coverage and replay

Four complete EKF2 definitions gained evidence on these domains. The total
is **29/222 (13.06%)**. The controller verdict covers unaided operation
through GPS entry. Aiding loss, resets on return to unaided navigation,
other mode transitions and full bootstrap remain open. [Ledger](catalog.json)

From the repository root with the benchmark's pinned source and inventory:

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/aiding_reset.py "$source_dir" "$inventory_dir" /tmp/reset056-final
python benchmarks/ardupilot/reset_symbolic.py "$source_dir" "$inventory_dir" benchmarks/ardupilot/checkpoints/056 /tmp/symbolic056
python benchmarks/ardupilot/receiver_reset.py "$source_dir" "$inventory_dir" /tmp/chain056-frozen
```

Add `--replay` to each command to reload the frozen artifacts and compare
fresh native results. Downstream runs consume the committed calibration and
symbolic expression.
