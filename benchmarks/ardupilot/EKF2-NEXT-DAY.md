# ArduPilot EKF2 — next 24 hours of work

Plan baseline: checkpoint 038, ArduCopter 4.5.7, source revision
`2a3dc4b7bf2507120f7378a7b2fde73185e0c325`. The day’s deliverable is a
reproducible verdict on the GPS origin-height correction across acceptance,
rejection and variable cadence, followed by a first direct height-fusion
test if time permits. All calls use actual compiled ArduPilot code with
controlled numerical inputs. Sensor simulation is unnecessary for these
member-level checks.

**Starting point.** Five of 222 indexed EKF2 definitions (2.25%) have
agreement on a recorded domain. The newest result covers both reference
height and variance for an accepted update at 200 ms. Its frozen equations
passed 4,096 held-out calls and 2,048 steps of free rollout. They failed
all 128 calls in each of three controls: inaccurate GPS, large innovation,
and 800 ms cadence. The timestamp was observed but has not been scored.
The tests call isolated members; integration with the estimator scheduler
and full state evolution remains open. [Coverage ledger](checkpoints/038/summary.json) · [Passes and failures](checkpoints/038/results.json)

| Elapsed work time | Experiment | Evidence to checkpoint |
|---|---|---|
| 0–4 h | Extend the existing origin-height probe to expose elapsed time, starting timestamp, height-source mode, GPS accuracy flag, and horizontal velocity. Vary positive variances, explicitly exercise gated and ungated calls, and probe timestamps across wraparound. | Source and build hashes, field types, numeric domain, query seeds and counts, and replayable examples from each branch. Repeat identical calls to check determinism. |
| 4–10 h | Fit the time-dependent variance prediction and conditional height correction from calls. Start without transferred operators; if a hint is tried, repeat without it under the same budget. Separate training and selection by episode. | Frozen equations, branch-specific selection errors, fit cost, and both baseline and extended results. Keep unsuccessful branches visible. |
| 10–16 h | Challenge the frozen model on fixed and jittered cadence, GPS flag switches, large residuals, source switches and values on either side of the gate. Carry reference height, variance and timestamp forward independently. | Target 4,096 fresh one-step calls and 32 independent 128-step episodes. Require absolute error at most 1e-8 for height (m) and variance (m²), exact timestamp and correct update/skip behavior. Publish the first failing prefix per regime, including any precision-specific exception. |
| 16–21 h | If the origin-height challenge passes, instrument one accepted barometric observation in `FuseVelPosNED`. Capture pre/post state, gain, covariance and the health decision, with positive-semidefinite covariance inputs. If the first challenge fails, spend this block reproducing and narrowing the failure, then rerun on fresh seeds after any refit. | A bounded domain, captured native transitions and a componentwise comparison; record whether the call used the complete member or an extracted block. A block result alone earns no whole-member claim. |
| 21–24 h | Reload frozen artifacts in a fresh process, replay successful and failing cases, and update the cumulative ledger on the existing `recursive` branch. | Models, source identities, commands, test results, wall time, numerical tolerances and counterexamples. Report both definition count and newly covered regimes. |

Budget is elapsed engineering time from the start of this plan. Additional
evidence for `correctEkfOriginHeight()` increases its domain coverage; its
definition already contributes one ledger entry. If a milestone misses its
criterion, the checkpoint should record the measured limit. Full EKF2
recovery remains the longer-term goal.

**Checkpoint 039 update.** The mixed-mode origin-height challenge passed
for height, variance, timestamp and update/skip behavior. An equality failure
from the pilot and the source-assisted evaluation-order choice are documented.
The outstanding native target in this plan is the accepted barometric
observation in `FuseVelPosNED`. [Recorded evidence](checkpoints/039/results.json)
