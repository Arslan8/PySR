# Entering navigation aiding from an unaided EKF2 state

The benchmark calls four complete, hash-verified native predicates and the
unaided decision branch of `setAidingMode()` at the pinned ArduCopter revision.
The core can stay unaided, start optical-flow aiding or start absolute aiding.
The harness supplies the result of the gyro calibration check. All behavior
after selection of the new mode, including resets, is outside this oracle.

## Decision at entry

Separate decision trees fitted from numerical calls represent GPS readiness,
range-beacon readiness, external-navigation readiness and optical-flow
availability. A fifth tree learns the caller using predictions from the four
frozen trees plus tilt, yaw, gyro and flow configuration. The benchmark
chooses these function boundaries using source access. This is supervised
composition. The competing flat tree sees the caller's raw inputs and the
same 32,768 caller examples. Only the composed model also receives 65,536
separate calls labeled by the helper functions.

| Native outcomes across 98,304 cases | Count |
|---|---:|
| Absolute aiding | 26,544 |
| Remain unaided | 71,064 |
| Relative aiding | 696 |

All four fitted predicates and the composed caller agreed with native. The
flat tree missed 372 decisions. Disabling the fitted GPS predicate changed
432 decisions. Every combination of nine binary inputs, four configured
GPS modes and three flow configurations was crossed with eight elapsed ages
and two clock origins, including rollover. These discrete inputs can overlap
training. The exhaustive comparison covers the categorical domains of the
first three predicates. Optical-flow presence is sampled across the 32-bit
clock domain, including elapsed ages 199 and 200 ms. [Results](results.json)

The model uses zero-based column indices. Helper and flat tree inputs, in
order, are origin valid, tilt aligned, yaw aligned, GPS quality for alignment,
GPS packet recalled, GPS configuration, beacon quality, beacon packet,
external-navigation packet, gyro calibrated, flow configuration and unsigned
flow age in ms. The caller's eight inputs are the four helper predictions
followed by tilt, yaw, gyro and flow configuration. A node has the form
`[column, threshold, if_at_or_below, if_above]`. Leaves use the native
labels absolute (0), none (1), relative (2). [Frozen trees](model.json)

## Using a searched GPS predicate inside the caller

PySR received the first five Boolean inputs above and one indicator for each
GPS mode (columns 5–8). Both the staged primitive run and the recursive run
selected the same expression after 80 iterations each:

```text
ready = x4 * (x3 * (x1 * x2)) * ((x1 - x8) * x0)
```

On the binary domain this requires an origin, tilt and yaw alignment,
acceptable GPS quality, a recalled packet and GPS mode other than 3. Both
models gave the exact numeric output on all 128 categorical combinations.
Neither selected a learned call. The recursive run used 91,176 evaluations
and the primitive run 92,761. [Search outputs and budgets](search.json)

In 32 fresh sequences the native and fitted cold receivers advanced separately.
The searched predicate ran on the fitted receiver's own origin, alignment
quality and packet recall. It then supplied the GPS argument to the fitted
mode decision. Tilt, yaw and gyro calibration were supplied step schedules;
other navigation sources were unavailable. Both candidate variants selected
the native entry frame in all 32 episodes, spanning 1,649 frames through
first entry. Starting GPS aiding on the first packet recall instead chose a
different frame in 27 episodes. The test stops at entry, before the native
position and velocity resets. [Per-episode comparisons](receiver.json)

## Replay

From the repository root with the pinned source and inventory:

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/aiding_entry.py "$source_dir" "$inventory_dir" /tmp/entry055
python benchmarks/ardupilot/aiding_symbolic.py "$source_dir" "$inventory_dir" /tmp/symbolic055
python benchmarks/ardupilot/aiding_receiver.py "$source_dir" "$inventory_dir" benchmarks/ardupilot/checkpoints/055 /tmp/receiver055-final
```

Repeat each command with `--replay` for a fresh-process verdict. The receiver
experiment uses the committed search tree and helper models. The full mode
controller remains open. The published coverage ledger adds four definitions
for a total of 25/222 (11.26%). [Source identities](catalog.json)
