# From geographic fixes to mixed GPS fusion and back to receiver quality

Checkpoint 052 tested GPS height and used zero horizontal innovation ratios
in the coupled filter. This experiment sends timestamped latitude, longitude,
altitude and N/E/down velocity through the compiled native receiver path and
its actual observation FIFO. Each trajectory corrects its delayed observation
for antenna displacement, selects height, fuses available velocity and
position channels and carries its own last velocity and position innovation
ratios into the next receiver quality check.

## Recovered numerical model

We queried the complete pinned `CorrectGPSForAntennaOffset()` member with
controlled offsets, matrices and angular increments. Basis-pair probes and
independent dense probes identified two sparse bilinear maps. Written with
familiar mathematical names, the fitted maps are

```text
project(R, a) = transpose(R) × a
angular(ω, a) = cross(ω, a)
```

Here `R` stores the estimator's previous navigation-to-body rotation.
Let `a` be antenna displacement minus accelerometer displacement in body
coordinates and `ω` be the delayed angular increment divided by its interval.
The corrected N/E/down position subtracts `project(R, a)`. When velocity
fusion is requested, velocity subtracts `project(R, angular(ω, a))`. The
same fitted projection therefore accepts both a displacement and the result
of another fitted operator. The executable model stores the nine and six
nonzero coefficients respectively. The experiment supplied the bilinear
family, the two probe boundaries and the composition order. The coefficients
and operand wiring within each map came from native outputs. This result
does not establish blind discovery of the estimator's decomposition.
[Frozen maps and projection parameters](model.json)

The geographic adapter also calls native `Location::get_distance_NE_ftype()`.
The candidate uses a source-guided local projection with fitted north scale,
longitude period, midpoint-latitude cosine scale and floor. Held-out calls
included 1,323 date-line crossings. The six corrected observation components
and both uncorrected position components matched exactly over 4,096 calls.
All 31 explicit boundary probes passed, including double values on either
side of the displacement guard, exact half-world longitude differences and
polar latitudes. Ignoring the antenna offset changed the observation beyond
1e-9 on 2,905 calls. [Isolated and mixed-update results](results.json)

## Held-out coupled replay

Each side receives the same numerical IMU samples, receiver messages,
barometer arrivals, configuration and initial conditions. Spatial payloads
remain fixed between receiver messages. The receiver starts from a 15-second
history of healthy fixes. Each side uses its delayed angular increment and
rotation. Its own feedback can affect future receiver quality, subsequent
height selection and subsequent navigation output.

| Observable | Native | Fitted |
|---|---:|---:|
| Filter updates over 8,192 fast frames | 2,902 | 2,902 |
| Delayed GPS packets recalled | 242 | 242 |
| Velocity consistency tests using N/E only | 101 | 101 |
| Velocity consistency tests using all three components | 44 | 44 |
| Updates receiving nonzero prior innovation ratios | 2,518 | 2,518 |
| Updates passing velocity, position and height gates together | 11 | 11 |

All 8,192 frames passed the 1e-9 absolute tolerance. Maximum absolute
current navigation output error was 1.68e-12. The zero-antenna control
exceeded tolerance on 933 of its 1,024 frames. The recorded example includes
the delayed velocity and position, the corrected six-channel observation
on both sides and the innovation ratios used by the receiver.
[Side-by-side observations and navigation outputs](coupled.json)

## Scope and replay

The benchmark uses one receiver at an established origin, absolute aiding,
available accuracy reports, positive delayed angular intervals on recalls
and the existing bounded IMU/prediction domain. It executes pinned numerical
members on isolated storage. Sensor prealignment, origin establishment,
receiver switching, GPS-loss resets and the full production scheduler remain
open. One complete EKF2 member earns new sampled coverage, bringing the
total to **16/222 (7.21%)**. The geographic helpers and GPS reader projection
add no EKF2 definitions to that count. [Coverage summary](summary.json)

Use the source and inventory from the parent benchmark. Run each command
again with `--replay` to compare its frozen outputs in a fresh process.

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/gps_geometry.py "$source_dir" "$inventory_dir" /tmp/geometry053
python benchmarks/ardupilot/continuous_imu.py "$source_dir" "$inventory_dir" /tmp/chain053-heldout --spatial-gps
```
