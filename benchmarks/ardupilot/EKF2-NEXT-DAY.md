# ArduPilot EKF2 — next 24 hours of work

## Next working day from checkpoint 063

The next milestone is a held-out comparison against the unmodified native Replay executable when compass and GPS observations arrive. The baseline covers nine logged channels on 6,000 disarmed ground frames with one IMU, optional pressure, and no GPS or compass. Peak absolute error was 2.98e-8 against a 1e-7 tolerance. The separate member ledger stands at 44/222 (19.82%) on its recorded domains. The member harness has exercised GPS entry. GPS entry in the complete executable remains open. [Baseline, commands and limits](checkpoints/063/README.md)

| Engineering hours | Work | Evidence to publish |
|---|---|---|
| 0–5 | Extend the benchmark input writer with independently seeded compass and GPS arrivals. Run neither, compass only, GPS only and both on the same ground IMU sequence. | Pin the native revision and save commands, seeds, input hashes and logs. Reproduce the control and identify which configurations reach alignment or GPS entry. |
| 5–12 | Run the frozen model on development episodes. Locate the first differing frame and channel. Trace the relevant packet timing, heading reset or aiding decision. | Show native and fitted values side by side and preserve the failing prefix. Identify any source-derived inputs or scheduling used to explain it. |
| 12–20 | Target the first isolated discrepancy. If it admits a symbolic fit, compare primitive and recursive search on identical training calls and iteration budgets, select on separate episodes, then freeze. | Publish equations, definitions used by subsequent search, budgets and elapsed times. Label scheduling repairs as source-guided. Record unchanged or unsuccessful fits. |
| 20–24 | Replay independent held-out episodes from reset with each trajectory carrying its own state. Run long enough to test aiding entry and record transitions never reached. | Report the nine baseline channels against 1e-7, horizontal position errors and exact frame agreement on observable aiding transitions. Publish per-mode results, first failures and coverage delta on this branch. |

A reproducible divergence is a deliverable for the day. Credit a new member only when its tested input domain, native outputs and held-out comparison are recorded. Output-channel agreement alone leaves the member count unchanged. The workload-specific adapter and diagnostics belong in this benchmark. [Generic recursive design strategy](../../docs/src/recursive-discovery.md#design-strategy)

## Historical plan from checkpoint 061

The ledger records sampled agreement for **43 of 222 indexed EKF2 member
definitions (19.37%)** on their stated domains. Three ground episodes
matched within 1e-9 across 45,152 frames with supplied level attitude,
output history and warmed readers. [Checkpoint report](checkpoints/061/README.md)

The next day's deliverable is a reproducible verdict on startup from numeric
accelerometer and IMU inputs through the first buffer-ready call. The time
windows are engineering estimates.

| Hours | Work | Evidence to publish |
|---|---|---|
| 0–5 | Bind the pinned native bootstrap and output-history reset. Drive fresh episodes with randomized readings. | Record initialized attitude, history and first ready call. Exercise nonlevel input, the acceleration cutoff and gaps in IMU emissions. Identify each supplied subcall result. |
| 5–12 | Train primitive and recursive searches on identical numeric observations and total iteration budgets. Select on separate episodes. | Freeze both models. Publish equations, used definitions, proposal history, times, seeds and derived features. |
| 12–20 | Test unseen sequences with independent native and fitted states. If startup passes, start navigation from each trajectory's own result. | Compare readiness and GPS transition frames exactly. Report peak errors against the existing 1e-9 rollout tolerance. Include a control advancing the buffer on every input and disclose any remaining prewarmed state. |
| 20–24 | Replay in a clean process and publish on this branch. | Record commands, source revision, splits and coverage delta. If startup diverges, publish the first failing prefix and identify where the coupled trial stopped. |

## Historical plan from checkpoint 057

The published ledger has sampled behavioral agreement for **31 of 222
indexed EKF2 definitions (13.96%)** on their recorded domains.
[Published baseline](checkpoints/057/README.md)

The in-progress compass trial identifies the next two engineering tasks.
With an already recalled sample, primitive and recursive searches both
returned `declination - atan2(east, north)` at 80 iterations apiece.
On seed 5804 all 24 episodes reset and reacquired aiding. Nine of 9,216
coupled frames exceeded the existing 1e-9 absolute tolerance. The first was
episode 14, frame 268. The worst error was 1.0422e-9. These preliminary
measurements do not advance the published ledger.

| Engineering time | Work | Evidence to publish |
|---|---|---|
| 0–5 h | Replay the failing prefix and trace the first difference through the native and fitted state updates. | Exact command, first differing quantity, side-by-side values and peak error under the original tolerance. |
| 5–12 h | Exercise the pinned native compass reader with timestamped randomized vector arrivals, missing samples and health changes. Model its sample selection and delay using training episodes. | Native and fitted acceptance, buffered timestamps, delayed vector and reset eligibility on independently generated episodes. Document fixed settings and unreachable branches. |
| 12–20 h | Connect each reader to its own reset and navigation state. Freeze the candidate before the new held-out trial. | Compare packet choice, reset frame, attitude, covariance, output history and GPS transitions. Include a control using the newest sample and rerun seed 5804 as a regression. |
| 20–24 h | Replay in a clean process and publish the verdict on this branch. | Commands, seeds, errors, failed prefixes, primitive and recursive equations and operator provenance. Credit only complete tested definitions on specified domains. |

The day ends with a reproducible verdict on the compass-to-reset path,
including any remaining divergence. Whole-filter recovery remains open.

**Checkpoint 058 result.** The first crossing is the output observer's
accumulated down-position residual. Isolated reset tests passed on 4,096
calls. Sampled coverage is now 39/222 (17.57%). Nine coupled frames remain
outside tolerance. The trace and the current search equations are available
together. [Evidence and replay](checkpoints/058/README.md)

## Historical plan from published checkpoint 053

The next working day targets the transition from a cold GPS receiver to
usable navigation observations in native EKF2. The published baseline has
sampled agreement for **16 of 222 indexed EKF2 definitions (7.21%)**.
Its coupled replay starts with a valid origin. The open question is whether
a candidate given receiver arrivals can establish the origin at the same
time and carry it through delayed fusion. [Baseline and scope](checkpoints/053/README.md)

Use repeated numerical calls to the compiled members at ArduPilot revision
`2a3dc4b7bf2507120f7378a7b2fde73185e0c325`. Keep the native adapter, field
selection, mode settings and source-guided wiring in the benchmark. The
generic learner receives numerical inputs and outputs. Use separate episodes
for fitting, selection and held-out replay. Local exploratory runs inform
this plan. Coverage advances only after a replayable verdict is published.

| Engineering time | Work | Acceptance evidence |
|---|---|---|
| 0–5 h | Verify the two-lane origin and GPS readiness probe. Exercise qualification, loss of readiness, a second origin offer and timing boundaries on either side of each cutoff. | Compare acceptance, readiness and stored coordinates on both lanes. Record fixed magnetic settings and the modes exercised. |
| 5–11 h | Compare primitive and recursive searches for the initial reference height on the same native calls, feature set and iteration budget. Freeze each selected equation before testing. | Publish equations side by side, definitions used, errors, cost and wall time. Mark whether a later search actually used an invented operator. |
| 11–19 h | Start the complete GPS reader with an empty local origin. Feed each trajectory’s own origin, packet history and delayed state into fusion. Include a control that accepts the first eligible fix prematurely. | Target 32 held-out episodes of 256 frames. Require exact discrete decisions and 1e-9 absolute agreement on the coupled numerical outputs. Report counts of acquisitions during live navigation as well as during warmup. |
| 19–24 h | Reload the frozen models in a fresh process, replay the previous established-origin case and publish the results on `recursive`. | Include commands, seeds, native and fitted outputs, the control and the first failing prefix if any. Update the ledger once per complete tested definition. |

The one-day deliverable is a reproducible verdict on origin acquisition and
its downstream effects. If the coupled replay diverges, publish the earliest
differing packet or state transition alongside the isolated results. Full
filter bootstrap, GPS-loss resets and production scheduling need further
experiments.

## Historical plan from checkpoint 049

**Deliverable.** Determine whether the candidate selects the same barometer
packet as native EKF2 and uses it at the same delayed update. Supply
timestamped arrivals, timing and initial state. Use repeated randomized
calls to compiled ArduCopter 4.5.7 at
`2a3dc4b7bf2507120f7378a7b2fde73185e0c325`. Restrict the coupled trial to
one IMU and barometric height aiding. Record fixed modes and source-guided
wiring in the evaluator.

**Baseline.** Sampled domain coverage is 12 of 222 indexed EKF2 definitions
(5.41%). The continuous replay passed 8,192 frames with externally supplied
fusion requests. [Baseline domain and outputs](checkpoints/049/README.md)

| Elapsed engineering time | Work | Evidence to publish |
|---|---|---|
| 0–5 h | Isolate native `readBaroData()` and the observation ring used by height selection. Trace admission, stored timestamp and payload, recall horizon and selected packet. | Source identities, build command, precision, initial buffer state and a deterministic replay. |
| 5–11 h | Fit admission and recall from training episodes, select on separate episodes and freeze the candidate. Exercise duplicate arrivals, delay changes, stale packets and a full ring. | Fitted rules, state transitions, seeds and supplied assumptions. If optional hints are tried, compare without them under the same budget. |
| 11–19 h | Feed held-out arrivals into independent native and fitted buffers. Drive each height request from that trajectory’s delayed timeline. Run a newest-packet control. | Target 32 episodes of 256 frames. Require exact availability, timestamps and selected payload at native precision. Compare coupled numerical outputs at the existing 1e-9 absolute tolerance. Record regime counts, worst errors and the first failing prefix. |
| 19–24 h | Reload the frozen artifact and replay the verdict on the same branch. | Publish native and fitted outputs side by side, control results, seeds, commands, wall time, failures and coverage delta. |

If ingress and recall pass but the coupled trajectory fails, publish both
verdicts and the first divergent handoff. Credit each whole indexed member
once on its tested domain. Ring helpers and previously counted members add
zero EKF2 definitions. GPS selection, mode switching and full-estimator
equivalence remain open.

## Historical plan from checkpoint 039

The next target is the vertical position correction for one accepted barometer
observation in native `FuseVelPosNED()`. The [frozen origin-height model](checkpoints/039/results.json)
passed its mixed-mode challenge. Current coverage is **5 of 222 indexed
definitions (2.25%)** on recorded domains.

| Engineering time | Work | Deliverable |
|---|---|---|
| 0–5 h | Pin the same native revision and isolate one vertical observation. Identify the probe boundaries, precision, enabled states, and whether covariance cleanup and attitude correction execute. | Reproducible native transition with prior state and covariance, measurement, gain, health decision and posterior values. |
| 5–11 h | Generate random states, positive-semidefinite covariances with varying off-diagonal entries, and positive measurement variances. Fit from repeated calls with disjoint training and selection seeds. | Frozen equations, supplied model-family assumptions, observed fields and optional hints. All ArduPilot adapters stay in the benchmark. |
| 11–19 h | Evaluate held-out calls for ordinary accepted observations and inhibited states. Exercise rejection separately if reachable. Compare each observed state, gain and covariance entry. | Tolerances fixed before testing, counts by regime, worst errors and replayable failures. |
| 19–24 h | Reload the frozen model in a fresh process and replay the verdict. Publish the probe, equations, configuration and results on this branch. | A checkpoint recording the native code exercised and the coverage delta. An extracted-block test adds zero whole-member recoveries. |

If the native probe fails to reproduce the transition, checkpoint the failing
case and build details. The one-day deliverable is a verdict on this update.

## Previous plan and outcome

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

**Checkpoint 040 outcome.** The isolated aided barometric update passed the
one-step and feedback tests, including off-diagonal covariance entries and
both magnetic and wind inhibition flags. The next integration boundary is
the upstream measurement gate and the downstream quaternion correction.
[Probe scope, equations and replay command](checkpoints/040/README.md)

**Checkpoint 042 outcome.** The coupled height gate, covariance and state
correction, and quaternion update agreed over 9,408 native-block transitions.
The bounded feedback test applied 1,881 corrections; the stress test exercised
1,975 covariance vetoes. The next integration target is the complete
`FuseVelPosNED()` member with the same seeded inputs and diagnostic state,
including timeout-triggered resets. [Domain and replay](checkpoints/042/README.md)

**Checkpoint 043 outcome.** The full pinned fusion member and native timeout
reset now run on isolated storage for height-only observations. Measured
coverage advanced to **6/222 (2.70%)** on recorded domains. Mixed velocity,
position and height fusion and coupling to covariance prediction remain open.
[Domain, results, and ledger](checkpoints/043/README.md)

**Checkpoint 044 outcome.** The frozen height gain transferred across six
mixed velocity, position and height channels in the complete fusion member.
Channel mapping and update order were recovered from native calls. The next
coupling target is propagation of state and covariance between observations.
[Mixed-fusion evidence and limitations](checkpoints/044/README.md)

**Checkpoint 045 outcome.** A fitted full covariance predictor now runs between
mixed updates. The ledger records sampled agreement for **7/222 (3.15%)** EKF2
definitions. The next missing part of the prediction cycle is native strapdown
state integration. [Equations, scope and replay](checkpoints/045/README.md)

**Checkpoint 046 outcome.** Native IMU increment correction, strapdown,
covariance prediction and mixed fusion now run in sequence on randomized
inputs. Sampled coverage reached **10/222 (4.50%)**. The delayed-to-current
output observer and timing/scheduling of real estimator updates remain open.
[Evidence and limits](checkpoints/046/README.md)

**Checkpoint 047 outcome.** The current and delayed navigation output, all four
tested history slots, and the observer feedback states matched across 6,215
calls driven by the prediction-and-fusion chain. Coverage advanced to
**11/222 (4.95%)**. The next missing link is native IMU downsampling and delayed
buffer recall between the current sample and the filter update.
[Observer experiment and replay](checkpoints/047/README.md)

**Checkpoint 048 outcome.** The complete single-sensor IMU read/downsampling
member matched across 9,216 fast frames, and its schedule drove 4,608 output
observer calls. Sampled definition coverage reached **12/222 (5.41%)**.
Next, use the recalled packet to drive the delayed filter and compare the
current output from that single input stream. [Evidence and replay](checkpoints/048/README.md)

**Checkpoint 049 outcome.** One continuous numerical IMU stream now drives
delayed prediction and fusion and current output with independent bias, state
and history feedback. All 8,192 frames passed. The definition count remains
12/222. Measurement availability still enters as externally supplied flags;
a next integration boundary is native measurement selection and buffer recall
before fusion. [Side-by-side output and domain](checkpoints/049/README.md)

**Checkpoint 050 outcome.** Timestamped barometer arrivals drove 358 height
requests over 8,192 coupled frames with zero packet mismatches. Sampled
coverage reached 13/222. The remaining height-selection boundary is source
arbitration and the associated state and noise updates in
`selectHeightForFusion()`. [Measured results and replay](checkpoints/050/README.md)

**Checkpoint 051 outcome.** The complete height selector ran on barometer
and GPS inputs. The candidate matched 670 source switches on the isolated
challenge, then supplied observations and variances to the coupled filter.
Sampled definition coverage reached 14/222. The next upstream gap is GPS
packet ingestion and delayed recall; the current test supplies GPS packet
availability and accuracy. [Methods, controls and outputs](checkpoints/051/README.md)

**Checkpoint 052 outcome.** Independent GPS readers now derive quality,
accuracy, availability and delayed height before height selection. Both
trajectories matched on 8,192 coupled frames. The full flight quality member
brings sampled coverage to 15/222. The GPS reader still assumes an established
origin. The next integration boundary is geographic position and velocity
from the receiver through mixed fusion and back into the quality test.
[Measured scope and outputs](checkpoints/052/README.md)

**Checkpoint 053 outcome.** Geographic fixes and three-component receiver
velocities now drive mixed fusion with delayed antenna correction. Each
trajectory supplies its own innovation ratios to the next receiver quality
check. All 8,192 coupled frames passed. Sampled coverage reached 16/222.
The next missing receiver boundary is qualification before alignment and
establishment of a usable origin. [Evidence and replay](checkpoints/053/README.md)

**Checkpoint 054 outcome.** The fitted receiver now acquires its origin from
numeric arrivals and executes the searched reference-height equation at
acquisition. All 8,192 held-out coupled frames passed. Sampled definition
coverage reached 21/222. The next integration boundary is the transition
from unaided to GPS aiding, including native position and velocity resets
and the response to loss of aiding. [Scope, outputs and replay](checkpoints/054/README.md)

**Checkpoint 055 outcome.** The native unaided decision and four readiness
predicates now have a fitted counterpart. A searched GPS predicate drove
the correct entry frame in all 32 cold-receiver trials. Coverage reached
25/222. The next target is to execute the position and velocity resets on
that frame and compare the resulting covariance and output history.
[Equations, caller tests and domain](checkpoints/055/README.md)

**Checkpoint 056 outcome.** A cold receiver and covariance-based gyro check
now drive the complete native mode controller through its position and
velocity resets. Forty-eight entry episodes and 4,608 subsequent IMU frames
matched on the recorded domain. Coverage reached 29/222. The next control
boundary is loss of absolute aiding and recovery, including resets and the
independent pass timers that trigger a mode change.
[Entry outputs, assumptions and replay](checkpoints/056/README.md)

**Checkpoint 057 outcome.** Twenty-four independently driven receiver/filter
episodes covered 44 losses of GPS aiding, 45 entries and 9,216 frames. The
fitted tilt recurrence and covariance now run through dropout and return.
Coverage reached 31/222. The open initialization boundary is how native EKF2
obtains a heading and applies a requested yaw reset to its attitude and output
history. [Measured domains and side-by-side outputs](checkpoints/057/README.md)

**Checkpoint 059 outcome.** A single compass reader now supplies the delayed
field for the first yaw reset. It matched on 8,192 challenge frames. An
independent GPS reader intervention isolated the earlier nine-frame failure.
Refitting its Earth-rotation input precision cleared all nine on the original
seed and passed two runs with actual compass arrivals. Sampled coverage is
40/222. The next boundary is repeated magnetic yaw fusion after alignment,
including rejected observations and its effect on covariance and attitude.
[Native measurements, controls and reproduction](checkpoints/059/README.md)

**Checkpoint 060 outcome.** Repeated compass yaw fusion and covariance
initialization bring sampled coverage to 42/222. A calibrated-prior run
matched all 412 applied and 650 skipped yaw updates, including downstream
GPS transitions. A cold-covariance run stayed unaided in both trajectories
on every frame. Next, execute the actual unaided horizontal observation
and height fusion and measure how long it takes the bias variances to
qualify for GPS. Preserve the cold non-entry run as a regression case.
[Equations, omission control and cold verdict](checkpoints/060/README.md)

**Checkpoint 061 outcome.** Starting with native covariance initialization,
a level stationary state and the production gyro-bias process-noise setting,
native and fitted trajectories first entered GPS aiding at the same frame in
three ground episodes (25.92–26.40 seconds). Unaided position updates and
height fusion were exercised through loss and reacquisition. Removing the
horizontal constraint prevented entry. A separate covariance guard improved
that negative control, which still exceeded numerical tolerance. Coverage
reached 43/222. The next startup boundary is deriving attitude and output
history from accelerometer readings and waiting for native IMU-buffer readiness
instead of supplying a level state and a prequalified reader.
[Equations, matched controls and scope](checkpoints/061/README.md)

**Checkpoint 062 outcome.** Two nonlevel ground episodes entered GPS aiding
from measured startup attitude, buffer readiness and zero GPS/tilt warmup.
All 12,768 coupled frames passed the 1e-9 tolerance. Isolated output-history
reset testing raised sampled coverage to 44/222. The next handoff to test
carries the native and fitted delayed IMU packets and their timing into
navigation. Startup still has supplied reset-service results. The symbolic
angle comparisons and pole failures are recorded separately from the
source-guided numerical repair. [Evidence and replay](checkpoints/062/README.md)

**Checkpoint 063 outcome.** The fitted model now reproduces nine logged
channels from the unmodified native Replay executable on 6,000 held-out
single-IMU, no-GPS ground frames with optional pressure measurements.
Delayed IMU handoff also passed in the separate GPS member harness.
The next comparison is to supply GPS and compass arrivals to the full
executable and track the first differing reset, aiding transition or output.
[Whole-executable and member-harness evidence](checkpoints/063/README.md)

**Checkpoint 064 outcome.** Native Replay with compass and GPS reached absolute aiding at frame 3,600 on both held-out seeds. The candidate matched all eleven channels until that frame, and through all 4,000 frames when either auxiliary sensor was absent. The remaining divergence begins at the GPS mode switch. [Results and reproduction](checkpoints/064/README.md)
