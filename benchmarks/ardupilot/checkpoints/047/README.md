# Delayed-to-current output observer

The oracle compiles the complete pinned `NavEKF2_core::calcOutputStates()`
definition and both native increment-correction members with ArduPilot's
quaternion, matrix and vector implementations. Each call returns the current
and delayed attitude, velocity and position, four complete history slots,
and 21 auxiliary values. These include all three vertical complementary-filter
states, angular correction, velocity/position error integrals, tracking-error
magnitudes and the two IMU-offset corrections. At each step the two trajectories
carry their own current output, delayed output, history and auxiliary state.

The source-guided predictor reuses the fitted increment equations, quaternion
product and rotation matrix from earlier checkpoints. The model family supplies
the filter integration order, frequency powers, delay and gain scheduling,
ring-buffer schedule, quaternion sign convention, and feedback structure.
Two interventions per training example compare the native outputs with and
without the scheduled history correction. From 256 such examples the model
estimates the three vertical-channel coefficients and proportional/integral
feedback coefficients. The latter are approximately 1 and 0.10000000149.
No reference formula is passed to an evolutionary search. This checkpoint
tests composition and calibration rather than autonomous structure discovery.

The standalone domain includes normalized quaternions, signed IMU increments,
positive integration intervals, one sensor index, zero and nonzero IMU offsets,
random target states, timestamp wrap, varying feedback time constants,
frequency from 0.1 to 2 Hz, and externally supplied update/skip decisions.
The oldest slot follows the youngest in a four-slot buffer. The tolerance
is absolute 1e-9 over all 81 observable scalar values. Reported maxima are
grouped into current, delayed, history and auxiliary outputs.

The coupled test connects the observer to the complete numerical members
for increment correction, strapdown, covariance prediction and mixed velocity,
position and height fusion. It makes one observer call on each filter update
and zero to two further IMU-only calls. Each side supplies its own EKF state
and bias estimates. Buffer timestamps determine the tested tracking delay.
Current and delayed IMU increments are independently generated; this harness
does not implement the production IMU downsampling or recall mechanism.
The production scheduler, output-buffer initialization, lane switching and
full-estimator equivalence remain open.

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/output_observer.py "$source_dir" "$inventory_dir" /tmp/output047
python benchmarks/ardupilot/output_observer.py "$source_dir" "$inventory_dir" /tmp/output047 --replay
```
