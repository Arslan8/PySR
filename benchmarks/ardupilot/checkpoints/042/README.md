# Coupled height gate, correction and attitude

This checkpoint composes three native oracles for the aided, airborne,
barometric, height-only case of `FuseVelPosNED()`. Height data is available,
timeout and touchdown are false, the active state limit is 23, and the fusion
variance also serves as the height-check variance. The harness executes:

1. The pinned member's height innovation test (lines 744–755), including the
   bad-IMU override, with a signed 16-bit gate setting.
2. The [checkpoint 040](../040/README.md) native state/covariance correction
   when the measurement passes.
3. Native `QuaternionT<double>::rotate(Vector3<double>)` on the resulting
   angular error when covariance subtraction succeeds. The oracle uses the
   upstream vector length, axis-angle conversion and multiplication code.

The candidate predicts state, covariance, quaternion, gate ratio and the
three-way decision. A rejected observation preserves the carried state.
Its source-guided model uses the squared normalized innovation and axis-angle
rotation families. Two native calls calibrate the gate floor and scale, and
a third calibrates the quaternion half-angle coefficient. It reuses the
frozen numerical correction from checkpoint 040 and the bilinear quaternion
product learned in checkpoint 007. Multiplication order and the native
small-angle cutoff were supplied. There was no evolutionary search here.

The one-step and stress rollout sample dense covariance priors spanning the
native variance limits. In the stress rollout only 32 of 4,096 steps applied
a correction. The bounded rollout rescales the initial priors below the
cleanup caps and keeps all gains enabled. Independent copies of the model
and native state, covariance and quaternion evolve across 128 observations
without a prediction step. The edge suite evaluates the two adjacent double
values and equality at the innovation gate for unit total variance. Results
include every step, the three decision counts (gate veto, covariance veto,
applied), maximum absolute errors and the first failing prefix if present.

This is a composition of source-verified blocks. Scheduler decisions,
timeouts and resets, GPS and velocity fusion, ground-mode diagnostics,
prediction between observations and whole-member dynamic state remain open.
The 5/222 definition ledger is unchanged.

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/height_gate_attitude.py "$source_dir" "$inventory_dir" /tmp/height042
python benchmarks/ardupilot/height_gate_attitude.py "$source_dir" "$inventory_dir" /tmp/height042 --replay
```
