# Prediction of all 576 covariance entries between native observations

The harness compiles the complete pinned `CovariancePrediction()` definition,
including its generated covariance arithmetic, covariance copy and variance
limits, on isolated double-precision storage. Random inputs vary unit
quaternion, six IMU increments, timestep, three gyro biases and scale factors,
vertical acceleration bias and vertical velocity. Magnetic and wind states
stay active. Aiding, 24 active states and the noise parameters are fixed.
Takeoff and magnetic reset flags are false, wind noise has no height-rate
scaling, and horizontal variances stay below the growth-freeze threshold.

The fitted model applies `P_next = F(u) @ P @ F(u).T + Q(u)` followed by the
previously measured diagonal limits. The congruence family, quaternion and
motion feature basis, process-noise time powers and filtered height-rate
family were supplied. The matrix and noise coefficients came from numerical
calls. There was no evolutionary search. At each of 384 calibration settings
the experiment queries a zero covariance and 24 positive-semidefinite diagonal
interventions. The application-independent learner estimates a column of F
from each rank-one response, assumes a positive diagonal and checks the
rank-one residual. Dense held-out matrices test the cross terms. Sparse least
squares coefficients in [model.json](model.json) specify how the estimated
maps change with the operating inputs.

The standalone challenge covers 1,024 independent calls and 32 independent
64-step sequences. The second challenge alternates covariance prediction and
the checkpoint 044 mixed observation update for 32 sequences of 96 steps.
Each trajectory supplies its own prior covariance, height rate, attitude,
velocity and bias estimates to its prediction. Both trajectories receive the
same randomized IMU increments and observations; native state centers the
observation distribution. All eight observation acceptance patterns occurred.
State propagation by the strapdown equations is still missing. This coupled
test exercises covariance prediction between measurement corrections with
the nominal state advanced only by measurement updates.

All tests use absolute tolerance 1e-9 and exact fusion decision flags.
The [report](results.json) includes separate maximum errors for the independent,
feedback and coupled tests. The ledger counts this new prediction member once.
The full filter, scheduler and operating modes outside the described domain
remain open.

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/covariance_prediction.py "$source_dir" "$inventory_dir" /tmp/cov045
python benchmarks/ardupilot/covariance_prediction.py "$source_dir" "$inventory_dir" /tmp/cov045 --replay
python -m pytest -q pysr/test/test_congruence.py benchmarks/ardupilot/test_coverage.py
```
