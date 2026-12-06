# Scheduling an EKF update from fast IMU samples

The native oracle runs the complete pinned `readIMUData()` body and the native
delta-angle, delta-velocity, bias, correction and timing helpers. The data
access adapter provides float32 numerical sensor readings for one enabled
gyro/accelerometer pair. The real EKF buffer implementation allocates, writes
and recalls each item. Each episode starts with an empty, zero-initialized
ring. No sensor simulation or vehicle-specific code enters the installed
learner.

One-frame interventions identify when an update becomes mandatory despite
frontend denial. One- and two-frame interventions with permission identify
the normal target and the frame-count offset. These fit a supplied threshold
family on the float32 period grid; small rational parameter ratios resolve
rounding uncertainty. A separate 512-sample calibration fits the moving
average and observes the integration-interval limits. The frozen rule is

    update = (permission and loop_dt * frames >= normal_target - offset * loop_dt)
             or loop_dt * frames >= forced_target

The targets are approximately 10 ms and 20 ms and the offset is half a
frame. The predictor composes the previously fitted rotation/product with
source-guided accumulation, reset, ring indexing, interval floors and delay
correction. The supplied frontend permission still comes from the caller.
This is source-assisted numerical recovery. No evolutionary search ran here.

Every native sample is checked for the update decision, frame counter,
indices, filled flag, rolling EKF period, current/delayed/accumulated packet,
quaternion accumulator, bias-corrected delayed increments, timing statistics
and every ring entry. Flags, counters, indices and timestamps must match
exactly; absolute tolerance for numerical outputs is 1e-9. Tests span
buffer depths 1, 4 and 13, forced updates, unsigned clock wrap, and raw
integration intervals below and above the sensor-reader limits. A separate
72-case challenge samples either side of the two schedule thresholds for
frame counts 1 through 12.

A second experiment supplies each observer with its own batching model's
current sample, delayed timestamp, buffer indices, update decision and
variable EKF average interval. The observers independently carry their
output histories on a four-slot ring. Here the delayed filter state is a
shared randomized input. Connecting that actual delayed IMU packet to
state propagation, covariance and fusion at variable cadence remains open.
Multi-sensor switching, inactive-lane estimation and end-to-end scheduler
behavior remain outside this domain.

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/imu_schedule.py "$source_dir" "$inventory_dir" /tmp/imu048
python benchmarks/ardupilot/imu_schedule.py "$source_dir" "$inventory_dir" /tmp/imu048 --replay
```
