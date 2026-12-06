# Initial magnetic heading and yaw reset

A recalled three-axis compass measurement now supplies the heading used by
the complete pinned `controlMagYawReset()` member. The fitted reset
receives the same measurement. It estimates yaw, updates the magnetic field
and covariance, rotates all six output quaternions and sets its own alignment
flag. The navigation test uses that flag before entering GPS aiding.

## What search learned

Both searches received the three components of a tilt-corrected magnetic
field and the selected declination in radians. The evaluator supplies roll
and pitch extraction, tilt correction, the configured declination source and
the numerical yaw target derived from the native reset quaternion. It gives
the learner arithmetic and the quadrant-aware primitive `atan2(y, x)`.
No initial expression or target-specific operator is supplied.

| Model, 80 iterations each | Selected heading | Max absolute error on 1,024 fresh calls |
|---|---|---:|
| Staged primitives | declination − atan2(east, north) | 1.21e-15 rad |
| Recursive discovery enabled | declination − atan2(east, north) | 1.21e-15 rad |

Neither selected scalar model used a newly invented operator. The recursive
tree executes inside the fitted reset. Each fit used 384 training and 128
selection examples. The populations, budgets and elapsed times are recorded.
[Search equations and trees](search.json)

The reset also reused the two-argument quaternion product previously
recovered from native calls at checkpoint 007. On 64 separate resets we
tried four operand orderings for two applications of this frozen operator.
The selected composition was
`product(history, product(conjugate(previous), updated))`.
Its largest component error was 3.34e-16. The three alternatives exceeded
1.7. The selection supplies this order on every subsequent reset.
[Ordering comparison](history.json)

## Whole-reset challenge

The controller and its callees execute native quaternion and matrix routines,
field initialization, covariance clearing, yaw-change accumulation and reset
bookkeeping. The fitted candidate uses source-guided decisions and numerical
storage layout, the searched yaw, and the selected history update. Native
pitch extraction passes through single-precision arcsine, including when
the surrounding state uses double precision.

The 4,096 held-out calls varied attitude, prior history, dense covariance,
field vectors, compass and table declination values, use of an already
learned field, airborne status, incoming reset requests and repeated reset
timestamps. There were 3,744 changed attitudes. Omitting the history rotation
gave a wrong output in each of those cases. The target is the full signed
quaternion, including every stored sample, and the complete covariance
matrix, field and exposed reset diagnostics. [Errors and source hashes](results.json)

The probe covers initial alignment and magnetic-state-only requests. The
compass is available, magnetic state learning is inhibited during reset,
and subsequent anomaly-driven, external-vision and GPS/GSF yaw resets are
outside the sampled domain. Magnetic input is already recalled; the DAL
reader and its FIFO require a separate test. The numerical compass and
table inputs in this experiment are randomized. No magnetic world model or
physical sensor simulation runs. Exact vertical magnetic fields with no
horizontal heading are outside the symbolic fit.

## Coupled navigation verdict

On seed 5804 the two trajectories selected the same initial reset frame in
24 of 24 episodes (frames 21–27), and both reacquired GPS aiding in every
episode. The largest reset diagnostic difference was 1.18e-12. The full
navigation gate **failed on 9 of 9,216 frames** under the 1e-9 absolute
tolerance. The peak discrepancy was 1.0422e-9 in observer memory.

The first crossing was episode 14, frame 268. The observer adds current
filter down position minus delayed output down position to its integral.

| Quantity | Native | Fitted |
|---|---:|---:|
| Previous integral | -590.0412038772608 | -590.0412038782597 |
| Filter down position | -7.709358574170923 | -7.709358574191832 |
| Delayed down position | -6.624077906628906 | -6.624077906642458 |
| Updated integral | -591.1264845448029 | -591.126484545809 |

This trace locates the tolerance crossing. It leaves open which upstream
fitted stage contributes most of the accumulated residual. The ledger
credits the isolated reset-domain measurements only. Eight additional
definitions bring sampled coverage to 39/222 (17.57%). The eight include
source-guided callees observed through controller outputs. [Navigation
trace](navigation.json) · [Ledger](catalog.json)

## Replay

From the repository root with the pinned source and its function inventory:

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/heading_search.py "$source_dir" "$inventory_dir" /tmp/search058-final
python benchmarks/ardupilot/mag_heading.py "$source_dir" "$inventory_dir" /tmp/mag058-learned
python benchmarks/ardupilot/navigation_cycles.py "$source_dir" "$inventory_dir" /tmp/nav058-final --seed 5804 --magnetic-heading
```

Repeat each command with `--replay` to evaluate fresh native calls and
compare with the saved results. The navigation command exits 1 for the
recorded tolerance failures, including on a matching replay. The coupled driver loads this checkpoint's
frozen tree and selected operator order. The scalar `atan2` implementation
runs independently of this benchmark.
