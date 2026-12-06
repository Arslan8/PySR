# Complete native height-fusion member and timeout resets

The oracle compiles the full pinned definitions of `FuseVelPosNED()` and
`ResetHeight(void)` unchanged, along with the covariance and quaternion
helpers they call. It runs in an isolated C++ harness that preserves the
upstream state layout. Three stored output slots, front-end configuration
values and DAL flags are provided by the harness. The horizontal position
and velocity observation flags stay false. Their unreachable reset methods
abort if called. The fusion method itself chooses when to accept the
barometric observation, invoke the real height reset, update the diagnostics
and proceed with state correction.

Each call scores 28 state/quaternion elements, 576 covariance entries and
22 additional values covering the last pass and reset timestamps, ground
innovation filter, terrain height, reset displacement, vertical fault flag,
stored and current output heights and velocities, gate ratio, timeout flag,
innovation and innovation variance. Four clock/flag fields require exact
agreement; the absolute tolerance for the numerical outputs is 1e-9.

Inputs vary the prior, barometer measurement and variance, gate setting,
ground/flight, timeout, bad IMU flag, wind/magnetic inhibition and availability
of GPS and external vertical velocity. When both velocity sources are available,
the ground/flight and native precedence rules apply. The source-assisted
predictor composes the previously fitted height update and quaternion product
with the gate and reset control flow and reset writes obtained from source.
The experiment establishes agreement on these observables within this domain.
It contains no new autonomous symbolic search. The complete production class,
scheduler, prediction between calls, touchdown, alternate height sources and
horizontal observation fusion remain outside this harness.

The [pilot](pilot.json) showed diagnostic mismatches. The native time interval
multiplies the unsigned millisecond count by a float literal before assigning
to double; the pilot performed the multiplication in double. After matching
the intermediate precision, the [fresh seeds](results.json) passed 2,048
single transitions and 32 independent 128-step feedback episodes, including
3,030 timeout calls. A separate process replayed the same results. The
[ledger](summary.json) now counts 6/222 EKF2 definitions with agreement on
recorded domains. Only the fusion member gained an entry. Reset behavior was
observed through the caller.

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/height_member.py "$source_dir" "$inventory_dir" /tmp/height043
python benchmarks/ardupilot/height_member.py "$source_dir" "$inventory_dir" /tmp/height043 --replay
```
