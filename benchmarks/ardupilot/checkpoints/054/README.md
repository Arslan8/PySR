# Native GPS readiness and origin acquisition

The fitted receiver starts without a geographic origin. Timestamped numerical
fixes drive its readiness decision, origin selection, packet buffering and
subsequent navigation updates. The oracle runs the pinned ArduCopter 4.5.7 C++
members against numeric DAL inputs. No sensor simulator is required.

| Held-out challenge | Native | Fitted |
|---|---:|---:|
| Origins established in two-lane trials | 62 | 62 |
| Complete receiver episodes acquiring an origin | 32 | 32 |
| Successful packet recalls in the receiver-only trial | 3,403 | 3,403 |
| Origins first established during live navigation, after warmup | 8 | 8 |
| Coupled filter updates | 2,856 | 2,856 |
| Delayed GPS packets recalled in coupled navigation | 244 | 244 |

The two-lane calibration identified 10,001 ms to qualify and 5,001 ms to
lose readiness on the isolated clean and faulted sequences. The test checks
each preceding millisecond as well as the transition. Two lanes can retain
different local origins when the shared origin changes. All 8,192 two-lane
calls and all 8,192 receiver frames agreed within 1e-9. Receiver discrete
outputs matched exactly. [Two-lane results](results.json) · [38 receiver outputs](receiver.json)

## What PySR found

Search received heights, two down-position estimates and an external-origin
availability flag. The benchmark supplied the choice of observed fields
and conversion to metres. The search learned which estimate to use and how
to combine it with the altitude. Both runs used three staged rounds and
36 total iterations, with identical arithmetic and conditional primitives.

| Search | Selected initial reference height in metres | Held-out maximum error |
|---|---|---:|
| Discovery disabled | external altitude if available, otherwise output down + fix altitude | 0 |
| Recursive discovery enabled | external altitude if available, otherwise output down + fix altitude | 0 |

Each frozen model matched 1,024 fresh native calls. Neither selected equation
used a learned call. The recursive run's exported expression tree executes
when the fitted receiver first acquires an origin. A single seed, unequal
evaluation counts and a shared Julia process limit timing comparisons.
[Equations, trees, counts and timings](search.json)

Each coupled trajectory advanced its own delayed state, receiver, origin and
current navigation estimate from the same arrivals. The largest current
output difference over 8,192 frames was 6.99e-12, rounded up. Accepting an
eligible fix before the qualification wait changed the output on 632 of 1,024
control frames, by as much as 0.0222 in the recorded output units.
[Coupled outputs and control](coupled.json)

## Scope and replay

The candidate combines measured timers, bit masks, filter weights, the
searched equation and earlier fitted components with source-guided wiring
and checks. The coupled challenge uses one receiver, an initialized IMU and
output observer, fixed aiding configuration and short numerical warmup
histories. The magnetic table is disabled and the magnetic field is already
learned. Diagnostic text, declination learning, full bootstrap, mode resets
and the production scheduler are outside the verdict.

Five complete indexed members gained sampled evidence, bringing the ledger
to 21/222 (9.46%). These are the readiness check, core origin setter, core
and frontend public setters, and complete GPS reader. A definition counts
once regardless of modes or calls. [Source identities and domains](catalog.json)

From the repository root, using the pinned source and its inventory:

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/gps_alignment.py "$source_dir" "$inventory_dir" /tmp/origin054-final
python benchmarks/ardupilot/origin_height_symbolic.py "$source_dir" "$inventory_dir" /tmp/search054
python benchmarks/ardupilot/cold_receiver.py "$source_dir" "$inventory_dir" /tmp/cold054
python benchmarks/ardupilot/continuous_imu.py "$source_dir" "$inventory_dir" /tmp/chain054-final --acquire-origin
```

Repeat each command with `--replay` to compare fresh native evaluations
against the saved verdict. Downstream experiments consume the frozen trees
and calibration in this checkpoint.
