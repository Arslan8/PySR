# IMU increments, strapdown, covariance prediction and mixed fusion

The oracle compiles the complete pinned definitions of `correctDeltaAngle`,
`correctDeltaVelocity`, `UpdateStrapdownEquationsNED` and `ConstrainStates` on
isolated storage with the upstream vector, matrix and quaternion translation
units. The raw inputs are random numerical increments and positive integration
intervals. The auxiliary buffer includes the prior navigation-to-body matrix,
filtered acceleration, optical-flow accumulators, terrain state, acceleration
diagnostics and the corrected increments observed at the member boundaries.

For each increment component, an unrestricted polynomial through degree two
in the candidate inputs (raw increment, scale, interval and bias) is fitted
on 128 native calls. Terms with negligible scaled coefficients are dropped.
The six frozen equations reduce, to coefficient rounding, to:

    angle[i] = raw_angle[i] * scale[i] - 100 * dt_angle * gyro_bias[i]
    velocity[N,E] = raw_velocity[N,E]
    velocity[D] = raw_velocity[D] - 100 * dt_velocity * accel_bias

The benchmark exposes index-zero sensor biases and uses a fixed 0.01 s
average filter timestep. The fitted rate of 100 is specific to this setting.
Separate interventions on held-out inputs test zero increments and zero
biases as well as signed random inputs.

The strapdown model uses source-guided rotation, velocity integration,
state limiting and terrain-update forms. Calls determine the quaternion
matrix coefficients, gravity, filter coefficients, position blend, unaided
limiter and 24 lower/upper bounds. The quaternion product comes from checkpoint
007. The [pilot](pilot.json) missed the limiter when calibration never excited
it. The final training distribution includes large prior horizontal filtered
accelerations. The fitter now reports an error if no limiter intervention
succeeds. No evolutionary search was used in this experiment.

The first feedback test varies aiding and separate raw IMU, earth-rate,
gyroscope bias and accelerometer bias inputs. The coupled test uses one
active sensor, passes each trajectory's prior bias estimates into the increment
corrections, then executes strapdown, covariance prediction and mixed
measurement fusion in that order. The strapdown output matrix is carried
into the next strapdown call. The current acceleration magnitude feeds the
velocity consistency gate. Each trajectory carries its own estimated state,
matrix, covariance and feedback variables. Random observations centered
around the native prior are provided identically to both. The oracle chains
complete numerical members from isolated adapters; it does not execute the
production scheduler, sensor buffer, mode management or output observer.
The coupled test fixes aiding on and exercises no timeout, magnetic-table
constraint, sensor change or reset.

The [results](results.json) report every step and the first failure if present.
Three source definitions gain sampled coverage: the two directly scored
increment helpers and the strapdown member. The constrain helper contributes
only internal behavior to this checkpoint.

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/strapdown.py "$source_dir" "$inventory_dir" /tmp/strap046
python benchmarks/ardupilot/strapdown.py "$source_dir" "$inventory_dir" /tmp/strap046 --replay
```
