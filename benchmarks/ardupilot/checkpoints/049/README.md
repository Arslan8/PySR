# From fast IMU increments to current navigation output

This experiment connects the frozen components from checkpoints 040–048. A
frame supplies a new numerical gyro/accelerometer observation, integration
intervals, the frontend permission bit, and an independently generated set of
potential velocity/position/height measurements. No delayed packet, delayed
filter state, estimated bias, update decision, or predicted output is an
external input. Both sides start at the same random initial condition.
There is no fitting in this benchmark.

The native IMU buffer persists across each 256-frame episode. A synchronous
callback advances the downstream native members before the next fast sample
is read. The candidate runs a separate copy of the pipeline. Both follow
these steps:

1. Update the IMU accumulator and ring; on a prediction step recall the
   oldest packet and its timestamp.
2. Use that packet's integration intervals, rotation, and velocity increments
   to propagate state and covariance. Apply the candidate observations that
   pass the fusion gates. Carry the resulting bias/scale into the next read.
3. At every fast frame, use the current IMU sample, delayed filter estimate,
   actual tracking delay, and that trajectory's own rolling EKF period to
   advance the current output and its history.

At the native boundary the harness recompiles pinned numerical members on
isolated storage. Source-guided period scaling adjusts bias correction,
state limits and covariance limits when the average interval changes.
The scorer checks both independently accumulated state trajectories, every
ring entry, the corrected-increment handoff, all 576 covariance entries,
fusion diagnostics, every observer history slot, current quaternion,
velocity, and position. Timestamps, update and fault indicators are checked
exactly; the numerical pass criterion is 1e-9 absolute error.

The [results](results.json) retain the first example with a populated delayed
slot, including full-precision native and fitted navigation outputs. The
negative control takes the newest buffered packet on a scheduled update and
uses its timestamp and data downstream. It scores current navigation output
on the first four held-out episodes.

For example, frame 6 in episode zero recalled a packet 29 ms old.
The table rounds both displayed outputs to nine decimals; the error uses the
original binary64 values.

| Observable | Native | Fitted | Absolute error |
|---|---:|---:|---:|
| North velocity (m/s) | -0.203720912 | -0.203720912 | 2.8e-17 |
| East velocity (m/s) | -0.019116543 | -0.019116543 | 6.2e-17 |
| Down velocity (m/s) | 1.984320321 | 1.984320321 | 0 |
| North position (m) | 0.946346422 | 0.946346422 | 2.2e-16 |
| East position (m) | -0.008806219 | -0.008806219 | 1.4e-16 |
| Down position (m) | 0.715391814 | 0.715391814 | 3.3e-16 |

Across all 8,192 frames, the maximum absolute error in any current navigation
output was 2.71e-12 or less. The newest-packet control exceeded tolerance on
1,021 of its 1,024 frames.

The domain uses a single IMU, a four-slot ring, absolute aiding, enabled
magnetic/wind states, externally supplied fusion requests, no timeouts, and
no sensor-offset displacement. Measurement values, availability and frontend
permission are generated independently of the outputs. This establishes
behavioral agreement of the composed numerical path. Invoking native sensor
selection, mode management, initialization and the production class's full
scheduler remains open. No new definition is added to the coverage ledger.

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/continuous_imu.py "$source_dir" "$inventory_dir" /tmp/chain049
python benchmarks/ardupilot/continuous_imu.py "$source_dir" "$inventory_dir" /tmp/chain049 --replay
```
