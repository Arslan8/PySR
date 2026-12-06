# Cold covariance to GPS entry on the ground

Starting from independently initialized native and fitted EKF2 covariances,
both trajectories first passed the compass-mode gyro-bias check at frame
2590 and entered GPS aiding at frame 2592 (25.92 seconds at 100 Hz).
Subsequent GPS losses and returns produced the same mode transitions.
Two fresh episodes, including a clock wrap, entered at 26.40 and 26.08
seconds and regained aiding after loss. No frame exceeded the existing
1e-9 absolute tolerance across all 45,152 frames of these three episodes.
[First trajectory](navigation.json) · [All trial outcomes](trials.json)

These times start at the first evaluated navigation frame. The trial
initializes a level stationary state and output history, warms the tilt
qualification and GPS reader, and injects timestamped numeric IMU, GPS,
compass and barometer arrivals. Ground pressure and magnetic field readings
vary around stationary values. Each path carries its own filter state and
covariance. This is a bench measurement of a specified initialization
domain. The production bootstrap routine, arming sequence, IMU-buffer fill
and complete flight scheduler are still outside this run.

## How a stored position becomes an observation

When unaided, a recalled height measurement can also request a horizontal
position update using the last known location. The full native
`SelectVelPosFusion()` body is compiled at the pinned revision. For its
isolated test, delayed packet availability, payload and barometric selection
are numerical subcall results; antenna offset is zero. Getters and queues
remain outside this isolated test. A synchronous call executes the native
`FuseVelPosNED()` body on the prior state and covariance.

The fitted selector detects its scheduling boundary by probing adjacent
floating-point periods and identifies source slots by assigning distinct
numeric values. A 4,096-case holdout compared all scheduling flags and
observation slots. A second test advanced independent native and fitted
state and covariance for 2,048 frames, comparing the posterior, innovation
ratios, filtered height innovation, pass clocks, request and exit flags.
All passed. The scope includes absolute and unaided operation, GPS settings
0–2, and the high-rate one-frame delay. Receiver changes, yaw realignment,
external navigation and nonzero antenna corrections are separate domains.
[Routing probe](selector.json) · [Posterior test](posterior.json)

The symbolic target was whether the native function actually used the
two stored position coordinates. Inputs were aiding mode, GPS availability,
height availability, magnetic fusion performed, previous deferral, period
below the measured cutoff, and GPS fusion setting. Fits used 768 training
calls and 256 selection calls; the final check enumerated all 192 combinations
with fresh payloads. Discrete settings recur across splits.

| Method, 100 iterations | Decisions wrong out of 192 | Selected learned calls |
|---|---:|---:|
| Staged primitives | 6 | 0 |
| Recursive discovery enabled | 0 | 0 |

On these Boolean inputs the selected recursive expression means **use stored
position when unaided and height is ready, except when this update is being
deferred**. The fitted path removes the stored-position choice from its
routing table and evaluates the searched expression to decide whether to
request position fusion and substitute those two coordinates. Both controls
used the same search seed. The recursive run retained a primitive expression;
the observed difference is a single-run outcome. [Literal equations, search
budgets and timing](hold.json)

## Why the cold start crossed the threshold

The previous covariance probe used gyro-bias process noise 0.02. In the
pinned revision the EKF2 `GBIAS_P_NSE_DEFAULT` setting is 0.0001. The matched
experiment changed that one noise parameter and kept the other benchmark
settings fixed. For the fitted path a zero-prior native query identified
the additive covariance at 100 Hz. The process model then matched 512 fresh
nonzero priors within 9.49e-20. [Noise calibration](noise.json)

| Seed 6101, 123.84 seconds | Bias threshold reached | GPS entry | Frames outside tolerance |
|---|---:|---:|---:|
| Previous noise, with unaided horizontal updates | Never | Never | 0 |
| Default gyro-bias noise, with unaided horizontal updates | 25.90 s | 25.92 s | 0 |
| Default noise, both trajectories omit unaided horizontal updates | Never | Never | 10,017 |

The last row is an intervention that disables part of the native selector's
requested posterior update. Without that horizontal observation, the position
covariance grew enough to exercise a previously unmodeled guard. Native
probes identified the two rows and columns that retain their previous
values when the sum of the two position variances exceeds 10,000. Independent
boundary tests, including adjacent representable values, passed on 1,024
priors. Omitting the guard failed 407 of them. On the long omission control
the guard lowered peak navigation discrepancy from 4.94e7 to 7.53e-7.
The control still exceeded 1e-9 starting at frame 1714. The earlier failure
and the remaining residual are preserved. [Guard probes](guard.json) ·
[Before/after traces](trials.json)

Sampled EKF2 definition coverage is **43/222 (19.37%)**. This checkpoint
adds the position/velocity selector on the recorded interface and domain.
The extended covariance test revisits a previously counted member.
[Coverage record](catalog.json)

## Reproduction

From the repository root with the pinned ArduPilot checkout and its inventory:

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
bench=benchmarks/ardupilot
python "$bench/position_selector.py" "$source_dir" "$inventory_dir" /tmp/selector061
python "$bench/hold_search.py" "$source_dir" "$inventory_dir" /tmp/hold061
python "$bench/ground_posterior.py" "$source_dir" "$inventory_dir" /tmp/post061
python "$bench/ground_noise.py" "$source_dir" "$inventory_dir" /tmp/noise061
python "$bench/covariance_guard.py" "$source_dir" "$inventory_dir" /tmp/guard061
ground() {
  python "$bench/navigation_cycles.py" "$source_dir" "$inventory_dir" "$@" \
    --compass-arrivals --rounded-phase --yaw-fusion --initial-covariance
}
ground /tmp/final061-full --episodes 1 --seed 6101 --ground-frames 12000 --default-gyro-noise
ground /tmp/final061-validation --episodes 2 --seed 6116 --ground-frames 16000 --default-gyro-noise
ground /tmp/final061-old --episodes 1 --seed 6101 --ground-frames 12000
ground /tmp/final061-guarded --episodes 1 --seed 6101 --ground-frames 12000 --default-gyro-noise --omit-ground-position
```

Append `--replay` to compare against saved outputs. Native and fitted controls
that miss the reacquisition or numerical gate write results before exiting 1.
Add `--omit-growth-guard` to reproduce the earlier unguarded omission.
