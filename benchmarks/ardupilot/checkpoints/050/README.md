# Barometer arrivals drive delayed height fusion

Checkpoint 049 received externally generated fusion requests. Here both
trajectories receive timestamped pressure-altitude samples. Each derives
its own height requests. The native reference executes the complete pinned
`readBaroData()` definition on isolated storage and upstream
`EKF_obs_buffer_t` push/recall code. A DAL adapter supplies numerical inputs.

## What was inferred

Calibration queried 161 interarrival intervals and 161 recall ages. Within
a monotone integer cutoff family it identified a minimum admission interval
of **71 ms** and an exclusive maximum recall age of **100 ms**. The unsigned
timestamp arithmetic, subtraction of sensor delay and half the filter period,
clamps, FIFO policy and takeoff branch are source-guided. The candidate tracks
its own previous accepted timestamp, latest stored packet and bounded queue.
These experiments use frozen scalar thresholds and existing fitted EKF
components. They establish sampled domain agreement. They do not demonstrate
autonomous PySR invention of a buffer or EKF.

| Held-out measure | Native | Fitted |
|---|---:|---:|
| Admitted arrivals in isolated test | 4,458 | 4,458 |
| Successful recalls in isolated test | 1,111 | 1,111 |
| Height requests across 2,915 coupled updates | 358 | 358 |
| Updates passing the height gate | 259 | 259 |

In the isolated test all six observables agreed exactly on 8,192 frames.
For example, on episode 0, frame 5 both sides admitted no new observation
and recalled the stored 1,187 ms sample with height 7.189556121826172 m.
Capacities ranged from one to eight with duplicate arrivals, clock rollover,
varied sensor delays, stale samples and intermittent reads. A control
consuming the newest buffered arrival disagreed on 1,143 frames.
[Calibration](model.json) · [Packet results](results.json)

The coupled test used a separate seed and 32 episodes of 256 IMU frames.
Each side computed its delayed timeline and derived its observations on that
timeline. The runner checked that feedback left the precomputed scheduling
decisions and horizons identical to each side's actual rollout. All packet
decisions matched. Every coupled frame passed the 1e-9 absolute tolerance.
Maximum absolute current navigation output error was 1.63e-12. The newest
barometer packet control exceeded tolerance on 1,018 of 1,024 frames.
[Coupled results and side-by-side outputs](coupled.json)

The coupled domain fixes barometric height as the active source, zero offset,
airborne conditions, 20 ms configured delay and a 10 ms configured filter
step for timestamp correction. The harness supplies observation noise and
maps recalled altitude to the negative-down observation. Source arbitration,
ground-effect noise scaling, timeout resets and the complete native
`selectHeightForFusion()` scheduler remain outside this run. One further
indexed EKF2 member has agreement on a recorded domain, bringing sampled
coverage to **13/222 (5.86%)**. [Coverage summary](summary.json)

## Reproduce

Use the pinned source and inventory from the parent benchmark. From the
repository root, run the following commands. Add `--replay` on the second
invocation of each experiment to check the saved results in a fresh process.

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/baro_arrivals.py "$source_dir" "$inventory_dir" /tmp/baro050
python benchmarks/ardupilot/continuous_imu.py "$source_dir" "$inventory_dir" /tmp/chain050 --barometer
```
