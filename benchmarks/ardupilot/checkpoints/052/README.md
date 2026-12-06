# GPS receiver messages drive height selection

The height selector in checkpoint 051 took GPS packet availability, delayed
height and quality as inputs. Here each trajectory derives them from repeated
receiver messages. It tracks its own accepted-message timestamp, accuracy
filters, quality timers and four-slot observation queue. The native oracle
compiles the complete `calcGpsGoodForFlight()` member and the timestamp,
accuracy, altitude and queue code from `readGpsData()` at the pinned revision.

## What the calls identified

A calibration sweep found a minimum message interval of 71 ms and minimum
fix status of 3. Timed interventions identified the speed quality filter's
first-stage weight (float32 0.2), 10 s peak decay, and innovation fail/pass
transitions at 1,001/10,001 ms. These results depend on the supplied filter
family and monitored state. The source guided packet layout, clock arithmetic,
hysteresis comparisons, and conversion of receiver altitude in centimetres
to height relative to an established origin.

For the three reported accuracy fields, 128 training calls on the speed
channel selected a decaying peak from four recurrence families. With an
available report the fitted expression is:

```text
retention = 1 - min(1, rate_per_ms * elapsed_ms)
accuracy = max(floor, min(cap, max(previous_accuracy * retention, reported_accuracy)))
```

The fitted rate is float32 0.0002 per millisecond. Configuration interventions
identified the cap and floor for each output. Speed, horizontal position and
vertical position use caps of 50, 100 and 100 respectively. The vertical
channel uses 1.5 times the configured horizontal position noise for its floor.
A missing accuracy report resets that channel to zero. The same numerical
function takes different previous states, receiver fields, caps and floors
on the three calls. [Parameters and alternative model losses](model.json)

## Observed behavior

In 32 randomized episodes, the native and fitted readers matched on **all
20 outputs on all 8,192 frames**, including 2,321 successful recalls and
633 frames with passing GPS quality. Treating a 3D fix alone as sufficient
for quality disagreed on 6,191 frames. For example, both sides recalled
timestamp 22,766 ms and height 10.4399995803833 m at frame 52 of the first
episode. Both capped vertical accuracy at 100 on that frame. Tests included
missing reports, rejected fixes, clock wrap, disabled GPS modes, delayed
packets and changes in convergence status. [Native and fitted vectors](results.json)

The independent coupled test keeps each receiver message fixed until the
next arrival. A healthy 15-second receiver history primes the quality timer.
The benchmark verifies that its precomputed GPS sampling horizons equal the
horizons subsequently produced by each side's closed-loop IMU trajectory.
Both sides use their own derived GPS observations, quality and variance,
plus the frozen barometer variance equation from checkpoint 051.

| Coupled observable | Native | Fitted |
|---|---:|---:|
| Successful delayed GPS recalls | 256 | 256 |
| Filter updates with good GPS quality | 1,301 | 1,301 |
| GPS height requests | 84 | 84 |
| Barometer height requests | 251 | 251 |

Every coupled frame passed at 1e-9 absolute tolerance. The largest current
navigation output error was 1.49e-12. Using fix status in place of the quality
filter caused navigation output to exceed tolerance on 626 of 1,024 control
frames. Including native compilation, isolated calibration and evaluation
took 5.0 s and coupled evaluation took 20.2 s on this host with concurrent
jobs. These are elapsed times for the experiment. [Coupled outputs](coupled.json)

## Can symbolic search find the shared numerical rule?

A separate experiment gave PySR three columns: previous accuracy, reported
accuracy and the retention factor. Retention was computed from the earlier
timing calibration. Only the native speed accuracy was supplied as a target.
Training used 512 calls, selection used 160, and each staged search received
36 iterations. The isolated calls used available, unclipped reports.

The original bounded search produced a poor switching condition. The
recursive fit passed 903/1,024 speed cases and 902 and 887 on the two
untuned recipient channels. The staged primitive fit passed zero on all
three. [Original outputs and errors](search.json)

The opt-in `conditional_predicate_trials` setting lets composed arithmetic
fragments compete as conditions in ordinary expression seeds. It uses the
same configured primitives and per-seed size bounds. It adds no receiver
variables, threshold values, max operator or application formula to PySR.
The follow-up used up to 512 existing trial fragments as conditions, kept
the same backend budget and used fresh test seeds.

Both searches selected the following expression. Each applies it unchanged
to speed, horizontal position and vertical position accuracy:

```text
where_positive(reported - retention * previous, reported, retention * previous)
```

Both matched **1,024/1,024** native outputs on **each** channel with zero
maximum error. The winning expressions contain no learned call. This
single-seed comparison supports the added condition search on this workload;
it does not demonstrate an advantage from recursive operator registration.
The manual and searched expressions can be evaluated independently.
[Refined outputs, expression trees and budgets](search-refined.json)

On a fresh coupled seed, the expanded expression tree from the recursive
search ran inside all three accuracy channels. The candidate still supplied
the calibrated retention, output cap/floor and missing-report policy.
It matched all 20 receiver observables on all 2,930 scheduled updates. The
8,192-frame rollout had zero failures and maximum absolute current navigation
output error of 1.33e-12. [Coupled results using the symbolic tree](coupled-symbolic.json)

## Domain and coverage

The test assumes one GPS receiver, absolute aiding and an established
origin. Horizontal displacement and velocity are zero. Coupled updates use
height-only observations and zero horizontal innovation ratios; isolated
tests vary both ratios. Source-guided altitude conversion, clamping and
arrival wiring stay inside the benchmark. Prealignment, origin creation,
magnetic-field initialization, horizontal geographic conversion and full
GPS velocity/position fusion remain open. Only the complete GPS flight
quality member earns new definition credit. The GPS reader is a partial
projection. Sampled coverage is **15 of 222 EKF2 definitions (6.76%)**.
[Ledger](summary.json)

## Reproduce

Use the source revision and inventory from the parent benchmark. Each command
accepts `--replay` to check its frozen results in a fresh process.

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/gps_arrivals.py "$source_dir" "$inventory_dir" /tmp/gps052
python benchmarks/ardupilot/continuous_imu.py "$source_dir" "$inventory_dir" /tmp/chain052-final --gps-arrivals
python benchmarks/ardupilot/gps_accuracy_search.py "$source_dir" "$inventory_dir" /tmp/symbolic052
python benchmarks/ardupilot/gps_accuracy_search.py "$source_dir" "$inventory_dir" /tmp/symbolic052-refined --composed-tests
python benchmarks/ardupilot/continuous_imu.py "$source_dir" "$inventory_dir" /tmp/chain052-symbolic --symbolic-gps
```
