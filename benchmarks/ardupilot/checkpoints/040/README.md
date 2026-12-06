# Native barometer height correction

The native oracle compiles extracted lines 814–828, 831–887 and 890–892 of
`NavEKF2_core::FuseVelPosNED()` at the revision in results.json, plus the
native symmetry, variance-limit and clamp helpers. The adapter fixes the
observation index to 5, aiding enabled, dtEkfAvg to 0.01, 24 active state
slots and touchdown false. Source and inventory hashes are checked before
compiling. The transition begins after measurement selection and innovation
gating and ends immediately before quaternion rotation. Its health flag
reports the covariance subtraction check.

With covariance column 8 and the measurement variance supplied as features,
degree-one rational regression returned, to rounding,

    K[i] = enabled[i] * P[i,8] / (P[8,8] + R)
    state'[i] = initial[i] + K[i] * (measurement - state[8])

The state residual coefficients, four gain masks and 24 variance limits were
estimated from calls. The outer-product covariance correction, symmetry,
clipping, health-check form and zeroing the first three initial state slots
were supplied from source inspection. This experiment uses the generic
rational fitter and numerical interventions. It measures source-assisted
recovery within a specified family. There was no recursive PySR population
search in this checkpoint.

The test draws dense positive-semidefinite covariance matrices for accepted
calls. A separate deliberately indefinite control exercises the health veto.
All four combinations of wind and magnetic inhibition occur. Seed 4005 tests
independent covariance and state feedback over 32 episodes of 64 corrections,
with no intervening prediction step. All 4,096 tested transitions agreed on
the health flag and met absolute tolerance 1e-9 on all 24 states, all 24 gains
and all 576 covariance entries. Fresh-process replay reproduced the results.
Whole-definition coverage stays at 5/222. The upstream measurement gate,
touchdown, quaternion, scheduler, and full estimator rollout remain open.

From the repository root, with the benchmark dependencies installed and the
pinned source and inventory available, run:

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/height_fusion_input.py "$source_dir" "$inventory_dir" /tmp/height040
python benchmarks/ardupilot/height_fusion_input.py "$source_dir" "$inventory_dir" /tmp/height040 --replay
```

The output directory contains the generated C++, shared object, fitted model,
test results and one complete native input/output capture per one-step regime.
