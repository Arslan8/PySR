# Repeated compass yaw fusion

A yaw reset establishes an initial attitude. The aligned filter subsequently
uses compass observations to correct attitude and correlated states, or to
reject the update. This trial compiles the pinned EKF2 `fuseEulerYaw()` body,
including its two Euler conventions, and compares both posterior state and
covariance after successive calls. Sampled EKF2 coverage is **42/222
definitions (18.92%)**. [Coverage evidence](catalog.json)

## What search recovered

The target was the innovation reported by the native function. Search received
numeric predicted yaw, north and east field components, and declination. Both
fits used 384 training and 128 selection observations with level attitudes
and angles in a continuous interval. A separate 1,024-case challenge covered
the full yaw circle. The evaluator supplies principal-angle wrapping, as well
as tilt compensation when calling the equation from a nonlevel attitude.

| Search, 80 iterations each | Selected innovation before wrapping | Max absolute error on the full-circle challenge |
|---|---|---:|
| Staged primitives | predicted yaw + atan2(east, north) − declination | 8.89e-16 rad |
| Recursive with the optional heading definition from checkpoint 058 | predicted yaw + atan2(east, north) − declination | 8.89e-16 rad |

The recursive search generated 36 candidate records containing the donor.
The selected expression used primitives. Both full description lengths were
seven, and both achieved the same held-out error. The coupled driver executes
the frozen recursive winner. [Equations, example candidate and budgets](search.json)

## How the posterior was reconstructed

The evaluator supplies the coordinate geometry, operating-mode branches,
Jacobian calculation and covariance-update structure. It reuses a numerical
gain model from checkpoint 040, quaternion multiplication from checkpoint
007, and the angle scale from checkpoint 042. Five controlled calls at a
level attitude identify the maximum applied innovation as 0.5 radians.
The gate uses the raw innovation; an accepted update uses the bounded one.

On 64 episodes of 32 updates, the native and fitted paths each carried
their own 28-component state, 24×24 covariance, yaw innovation, test ratio,
health flag, numerical fault flag and last-update time. All 2,048 transitions
passed an absolute tolerance of 1e-9. There were 1,340 changed posteriors
and 708 skips with identical prior and posterior. On the ground, 684 large
innovations produced corrections even though the health gate failed.
Six additional probes straddled the early-return guard in both Euler
conventions. [Transition errors and guard probes](yaw.json)

This benchmark uses compass yaw with a valid measurement-noise variance
and a positive semidefinite initial covariance. It excludes external vision,
GSF yaw and three-axis magnetic
field fusion. Navigation exercises a single always-selected compass with
fixed offsets and occasional unhealthy readings. The external evaluator calls
the native update members in sequence; the complete production selector and
flight scheduler still need independent evaluation.

## Coupled navigation and a negative control

On seed 6003, with the checkpoint 059 receiver and calibrated initial gyro
bias covariance, the native and fitted readers recalled 1,110 packets.
After alignment both yaw filters applied 412 updates and skipped 650.
All 9,216 frames and all 24 GPS reacquisition episodes passed. The largest
yaw diagnostic discrepancy was 4.84e-13 and the largest navigation discrepancy
was 5.23e-12. Discarding just the fitted yaw state and covariance corrections
made 8,606 frames exceed tolerance on the identical inputs. The first
divergence was episode 0, frame 21.

| Episode 0 observation | Innovation (rad) | Gate ratio | Native and fitted decision |
|---|---:|---:|---|
| Frame 33 | 1.402548 | 1.407527 | Skip |
| Frame 110 | 0.034860 | 0.000924 | Apply correction |

[Navigation results](navigation.json) · [Omission control](omission.json) ·
[Search configuration, operators and round decisions](search-history.json)

## Startup covariance and numerical failure recovery

Using the compiled `CovarianceInit()` as a numerical callable, 11 independent
parameter probes identified constant diagonal entries and which entries
depend on each noise setting or the squared filter time step. The evaluator
supplies a diagonal constant/linear/quadratic family and float32 precision
on four noise parameters. The candidate matched all 576 entries and the
optical-flow variance in 1,024 held-out calls starting with arbitrary dense
matrices. Peak error was 1.09e-19. A separate negative projected variance
probe caused the yaw update to reset covariance and mark the numerical
fault. Native and fitted both accepted the next valid update.
[Initialization parameters and evidence](init.json)

With that initialization substituted for the calibrated prior, seed 6005
matched on all 9,216 numerical frames. **Neither trajectory entered GPS
aiding.** The lowest observed maximum gyro-bias variance was 1.78e-7,
above the 6.85e-10 compass-mode cutoff for a 0.01-second step. The
stored readiness flag was true on 311 frames in each trajectory; that
latched diagnostic can predate the current variance check.
The benchmark therefore failed its required reacquisition gate. These
episodes last 3.84 seconds and the harness does not yet run the production
unaided position constraint coincident with height fusion. Longer
initialization trials with the actual unaided updates are needed. [Cold
run and bias variance diagnostics](cold.json)

## Reproduction

From the repository root with the pinned source and function inventory:

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/yaw_innovation_search.py "$source_dir" "$inventory_dir" /tmp/search060
python benchmarks/ardupilot/initial_covariance.py "$source_dir" "$inventory_dir" /tmp/init060
python benchmarks/ardupilot/yaw_fusion.py "$source_dir" "$inventory_dir" /tmp/yaw060-final
python benchmarks/ardupilot/navigation_cycles.py "$source_dir" "$inventory_dir" /tmp/nav060-final --seed 6003 --compass-arrivals --rounded-phase --yaw-fusion
```

To reproduce the omission control, add `--omit-yaw-posterior` to the navigation
command with a separate output directory. It writes the divergence report
and exits 1. For the cold trial use seed 6005 and add `--initial-covariance`
instead. Its missing transitions also produce exit 1.

Append `--replay` to reload saved search models or compare a fresh native
trajectory with the corresponding saved output.
