# Predicting outputs from the full native EKF2 executable

ArduPilot's unmodified `Replay` program and the frozen fitted equations
agreed on nine observable output channels across **6,000 held-out frames**.
The experiment used three fresh seeds (6350–6352), each run with pressure
updates enabled and disabled. Each run starts a fresh process and spans
10 seconds at 100 Hz. The largest absolute difference on any channel was
2.98e-8. The native logger exports float32 values. We compare after casting
predictions to float32, with an absolute tolerance of 1e-7 on each channel.
[Per-run outputs, errors, controls and input hashes](full-replay.json)

The test runner writes numeric delta-angle and delta-velocity observations
and optional pressure heights to a DataFlash input. It reads the format
table from the pinned C++ headers. It supplies a single IMU, zero trim and
offset, a home location, no GPS or compass, and a disarmed ground condition.
The EKF2 update and logging triggers call the production frontend. The input
file contains zero EKF state records. All expected outputs come from the
native process. No previous EKF output is fed back to the fitted trajectory.

| Held-out comparison | Frames outside 1e-7 |
|---|---:|
| Fitted startup, delayed IMU, pressure and heading updates on their tested domains | 0 / 6,000 |
| Advance the IMU clock during bootstrap | 5,694 / 6,000 |
| Omit pressure updates on the three pressure runs | 2,778 / 3,000 |
| Omit predicted-heading covariance updates on those runs | 1,256 / 3,000 |

At frame 49 the frontend finishes bootstrap and calls the regular filter
update on the same input. The observer sees a second read of that sample.
Until then the core retains its initial IMU timestamp while the caller and
pressure clocks advance. The isolated bootstrap fixture previously advanced
the IMU clock on each call. That assumption gave the right readiness frame
but the wrong age for early delayed packets and the wrong observer gain.

The four quaternion components are read from `NKQ`. North/east/down velocity,
down position and down-position derivative are read from `NKF1`. With pressure
enabled, the fitted pressure buffer spans startup and feeds the existing
unaided position/height posterior. After tilt qualification, a scheduled
predicted-heading observation can leave the state unchanged at that instant
while changing covariance and the gains on later observations. Supplying
Replay's configured initial velocity noises and carrying that covariance
update resolved failures from the development runs. [First failing frames and measured interventions](development.json)

This is sampled equivalence of logged outputs on the stated input domain.
The fitted program combines earlier numerical discoveries with source-guided
wiring, parameter defaults and scheduling. It does not infer the identity of
the program from its observations. The complete-executable experiment has
yet to cover GPS aiding, magnetic heading, multiple IMUs, arming or flight.
Member coverage remains **44/222 (19.82%)**. These trials exercise composition
of earlier members and add no new member to the ledger.

## Coupled GPS experiments using the member harness

A separate harness keeps the startup IMU ring and passes its delayed packet
to strapdown and covariance, its current packet to the output observer,
and its delayed timestamp to GPS, pressure and compass readers. On 9,216
isolated calls, the native and fitted flags, indices and timestamps matched
exactly; peak numerical difference was 3.61e-16. An initially empty history
produced 1,487 differing frames. Advancing the IMU clock throughout bootstrap
produced 2,848. The tested ring depths were 1, 4, 13 and 26. [IMU trials](imu.json)

The coupled GPS harness uses four slots and retains supplied startup reset
service results. Both episodes entered GPS aiding at 31.28 and 31.12 seconds.
At both raw rates the two lanes agreed across all 12,768 navigation frames
within 1e-9. At 200 Hz the observer also processed 12,768 intermediate
raw arrivals. The harness calls its aiding controller at 100 Hz. Changing
the fitted strapdown and covariance inputs to the newest IMU packet broke
agreement at the first prediction and on all 6,384 control frames.
[100 Hz](navigation.json) · [200 Hz](fast.json) · [Newest-packet control](newest.json)

For the default gyro-bias setting the measured variance scales with the
fourth power of the IMU interval. Searching numerical zero-prior outputs
gave the same normalized formula in both searches. With x equal to the
interval divided by 0.01 seconds, both returned `x * (x * x) * x`. Each used
80 iterations, 256 training rows, 128 selection rows and 1,024 held-out
rows. Neither selected a learned operator. Rescaling the earlier fitted
variance laws passed 2,048 separate dense-prior covariance tests with
peak error 8.68e-19. [Search results](noise.json) · [Saved searches](searches.zip)

## Reproduction

Use PySR's Julia environment for the symbolic fit and install `pymavlink`
in the Python benchmark environment for decoding Replay output. With the
pinned ArduPilot checkout, build its host Replay target. The upstream build
also uses a C++ compiler, empy 3.3.4, dronecan and future.

```sh
cd "$source_dir"
git checkout 2a3dc4b7bf2507120f7378a7b2fde73185e0c325
git submodule update --init --recursive modules/waf modules/mavlink \
  modules/DroneCAN/DSDL modules/DroneCAN/libcanard modules/DroneCAN/dronecan_dsdlc
./waf configure --board sitl --no-submodule-update
./waf replay -j8
```

Then from the PySR repository root:

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
b=benchmarks/ardupilot
python "$b/replay_comparison.py" "$source_dir" /tmp/full-ekf2 --seed 6350 --frames 1000
python "$b/imu_handoff.py" "$source_dir" "$inventory_dir" /tmp/imu063
python "$b/variable_noise.py" "$source_dir" "$inventory_dir" /tmp/noise063
python "$b/navigation_cycles.py" "$source_dir" "$inventory_dir" /tmp/nav063 \
  --imu-handoff --bootstrap --cold-readers --compass-arrivals --yaw-gate-challenge \
  --rounded-phase --yaw-fusion --initial-covariance --default-gyro-noise \
  --episodes 2 --seed 6310 --ground-frames 6000
python -m pytest -q "$b/test_imu_handoff.py"
```

Add `--fast-imu` for the 200 Hz trial. Add `--newest-imu` with one episode
to reproduce the expected failing intervention. The Replay comparison writes
each input file, native console, decoded observations and comparison to
the output directory. The regression test uses a [small native fixture](native-fixture.json).
