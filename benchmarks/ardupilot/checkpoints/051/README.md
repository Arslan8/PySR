# Selecting height observations across barometer and GPS

Checkpoint 050 fixed the active height source and supplied observation noise.
This experiment runs the complete pinned `selectHeightForFusion()` member
with the real barometer read, FIFO recall and filtered offset calculation on
isolated storage. The candidate receives timestamps, observations, frontend
settings and sensor status. It carries its own source, offset, takeoff
reference, previous observations and queue between calls.

## Learned switching behavior

On calls configured for GPS, a valid origin and good reported quality allow
a switch from barometer to GPS while the last GPS update is **under 500 ms**
old. A currently selected GPS source can remain active through **2,000 ms**;
it falls back at **2,001 ms**. Switching the configuration to barometer
selects barometer. In particular, an age of exactly 500 ms can produce
different choices for identical current inputs depending on the previous
choice.

Calibration searched the integer GPS-age response from 0 through 3,001 ms
for changes, then queried every combination of previous source, configuration,
valid-origin and quality flags in each discovered interval. Timeout durations
were read from native output for four combinations of vertical-velocity and
timeout flags. The transition table, thresholds and durations are frozen in
the [model](model.json). The chosen inputs, state representation, numerical
offset filter, clamps, noise equations and observation routing are
source-assisted. Separate scalar symbolic searches are recorded below.

| Held-out result | Native | Fitted |
|---|---:|---:|
| Source changes over 8,192 isolated frames | 670 | 670 |
| Barometer height requests in those frames | 1,884 | 1,884 |
| GPS height requests in those frames | 307 | 307 |
| Barometer requests in the 8,192-frame coupled run | 221 | 221 |
| GPS requests in the coupled run | 622 | 622 |

Thirteen outputs were checked, including source, buffered height, offset,
takeoff reference, measurement, down observation, variance, timeout interval
and flags. Held-out episodes exercised unsigned clock wrap and equality at
the source and timeout boundaries. The largest absolute error was 1.14e-13
in observation variance. A control that forgot the previous source made 316
incorrect choices. [Isolated results](results.json)

During coupled replay, each selector used its trajectory's propagated down
position and delayed horizon. Its variance, down observation and fusion
request drove the frozen correction and output observer. The largest current
navigation output error was 1.21e-12; the tolerance was 1e-9. The memoryless
selector caused navigation output failures on 703 of 1,024 control frames.
The first example includes the native and fitted output vectors.
[Coupled results](coupled.json)

## Symbolic search on a native output

The learner saw three columns: configured barometer noise, takeoff flag and
touchdown flag. The target was observation variance returned by the compiled
member. Each search received 384 training and 128 selection calls, one seed
and 36 total search iterations. Noise stayed inside the unclipped interval.
Both flags could be true on the same call. No source names, intermediate
values, formula hints or known functions went into the search.

With arithmetic primitives, the staged baseline passed 0/1,024 fresh cases
at 1e-9 absolute tolerance (RMSE 33.59). Recursive search invented
`f1(a,b) = a + a + a*b` and selected a nested expression with four calls.
It also passed 0/1,024 cases (RMSE 15.80). The operator participated in
search, but the selected equation failed to recover native variance.
[Both equations, budgets and errors](arithmetic-search.json)

A follow-up gave both methods the same generic `where_positive` primitive
and archive-based conditional seeding. It retained the 36-iteration budget
and used a new held-out seed. Both returned this same expression, with
`s` the configured noise, `t` the takeoff bit and `d` the touchdown bit:

```text
s * (where_positive(d + t, s + (s + s), d) + s)
```

On the binary-flag domain this computes four times the squared noise when
either flag is set, and the squared noise otherwise. Both models matched all
1,024 native variances exactly. Recursive search generated 203 unsupplied
candidates using learned calls. The selected expression contained zero
learned calls. This single-seed result establishes no advantage from
recursive discovery. [Both search outputs](conditional-search.json) ·
[Frozen expression](variance-tree.json)

A third independent seed used the saved symbolic expression to supply the
barometer variance inside the selector and the downstream fusion gate. The
benchmark clamps the noise input at the native bounds before evaluating the
tree. Across 8,192 frames (2,882 filter updates) there were
0 failed frames and 0 selector mismatches at tolerance.
Maximum absolute current navigation output error was 9.88e-13.
[Coupled replay with the symbolic equation](coupled-symbolic.json)

## Scope and replay

The domain enables barometer and GPS height sources. The test supplies GPS
packet availability, delayed GPS height, quality flags and timestamp.
The isolated test varies last-pass age independently. The coupled test
keeps the time since last pass at zero and exercises ordinary fusion without
timeout resets. Rangefinder, beacon, external navigation and GPS-origin
correction are disabled. This adds one definition with sampled agreement on
its documented domain, bringing coverage to **14/222 (6.31%)**.
[Coverage ledger summary](summary.json)

From the repo root, using the pinned source and inventory, run each command
again with `--replay` to compare the frozen results in a fresh process.

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/height_selection.py "$source_dir" "$inventory_dir" /tmp/select051
python benchmarks/ardupilot/continuous_imu.py "$source_dir" "$inventory_dir" /tmp/chain051 --height-selection
python benchmarks/ardupilot/height_noise_search.py "$source_dir" "$inventory_dir" /tmp/noise051
python benchmarks/ardupilot/height_noise_search.py "$source_dir" "$inventory_dir" /tmp/noise051-conditional --conditional
python benchmarks/ardupilot/continuous_imu.py "$source_dir" "$inventory_dir" /tmp/chain051-final --learned-height-noise
```
