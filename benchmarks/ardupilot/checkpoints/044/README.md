# Transfer a fitted height gain to mixed native fusion

Seven calibration calls to the complete pinned `FuseVelPosNED()` member
identify which state slot each scalar observation corrects and the order of
the six corrections. Six small, isolated interventions use diagonal prior
covariance. A seventh uses dense prior covariance so each correction changes
the expected residuals of later observations. The calibration compares
candidate residuals to native innovation diagnostics and advances with the
previously fitted correction. These diagnostics are privileged observables.
The integration benchmark supplies the observation groups, gate rules,
numerical feature roles and update family. It uses the frozen checkpoint 040
rational gain for every channel, the gate scale from 042 and the quaternion
product from 007. No evolutionary fit or refit of the gain takes place.

The native wrapper enables all eight combinations of velocity, position and
barometer group flags, with optional GPS vertical velocity, variable reported
accuracy and satellite noise scale, wind/magnetic inhibition, and the
bad-IMU override. Ground, touchdown, timeouts and accelerometer maneuver
noise are disabled. Covariances stay below the independent horizontal glitch
reset threshold. The copied implementation still aborts on any unexpected
horizontal reset. Each call starts with clean diagnostics. The feedback
test carries the 28 state and quaternion entries and the 24-by-24 covariance
between calls. Native priors guide the distribution of observations, which
are identical for both trajectories. No prediction step intervenes.

Absolute tolerance is 1e-9 for state, attitude, covariance, innovations,
innovation variances, group ratios and accumulated tilt error. Gate pass,
bad-IMU and fusion fault indicators require exact agreement. All 2,048 fresh
one-step calls and 32 sequences of 96 steps passed. Each of the eight group
acceptance patterns occurred in both tests. All six corrections ran without
a covariance veto in 187 calls. The independently relabeled probe and the
reversed-order control are in [results.json](results.json). A preliminary
order-calibration attempt with large unscaled covariances produced ambiguous
residuals. The final experiment scales its calibration prior below the native
diagonal caps and explicitly rejects ambiguous matches.

This extends sampled coverage of one previously counted member. The ledger
remains at 6/222 EKF2 definitions. IMU propagation between mixed observations,
horizontal resets and complete scheduler behavior remain open.

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/mixed_fusion.py "$source_dir" "$inventory_dir" /tmp/mixed044
python benchmarks/ardupilot/mixed_fusion.py "$source_dir" "$inventory_dir" /tmp/mixed044 --replay
```
