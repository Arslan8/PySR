# Native EKF2 with compass and GPS inputs

The fitted ground model reproduced eleven logged outputs up to the frame where the complete native Replay executable switched to GPS aiding. On two unseen seeds the switch occurred at frame 3,600 (36 seconds after the first input). The candidate continued its unaided position update and diverged on that same frame. Each run lasted 4,000 frames at 100 Hz. [Per-run results and first differing values](held-out.json)

| Sensors added to IMU and pressure | Frames within 1e-7 across all eleven channels | First difference | Native GPS aiding |
|---|---:|---:|---|
| Neither | 8,000 / 8,000 | — | No |
| Compass | 8,000 / 8,000 | — | No |
| GPS | 8,000 / 8,000 | — | No |
| Both | 7,200 / 8,000 | 3,600 on both seeds | Yes |

Channels are the four quaternion components, north/east/down velocity, north/east/down position and down-position derivative. Before aiding, horizontal position with a qualified receiver comes from the latest fix relative to its latched origin. In runs with GPS only this output varied even though native GPS aiding never started. In the combined runs the peak horizontal errors after the switch were 0.078 m north and 0.063 m east (rounded up). Ground alignment, mode transitions and GPS diagnostics are recorded in the JSON. Status changes list the zero-based frame and native fields FS, TS, SS and GPS. Bit 13 of SS indicates GPS aiding.

## What changed the prediction

With the checkpoint 063 model, the first compass discrepancy on development seed 6400 was at the first regular filter update (frame 49). Native Q4 was -0.077639 and the model returned -0.001623. With GPS alone the first difference was at frame 74. Native north velocity was 0.00424926 m/s and the model returned 0.00423393 m/s. The no-additional-sensors control passed. [Frozen baseline on all four configurations](development.json)

The benchmark now feeds timestamped magnetic observations through the previously fitted packet reader. On a delayed packet it runs the fitted heading reset, rotates the output history and applies the heading correction. Before GPS aiding, a healthy receiver changes the horizontal observation noise multiplier from one to two. The benchmark also uses the previously measured qualification interval and geographic projection for the horizontal outputs. The scheduler, configured declination and multiplier are source-guided. This experiment reused frozen fits and made zero new search calls. It supplies no new comparison of recursive versus primitive search.

The input is a numerical DataFlash stream with no EKF state labels. Each episode runs the unmodified native executable from revision `2a3dc4b7bf2507120f7378a7b2fde73185e0c325`. GPS fixes arrive every 100 ms and compass samples every 50 ms. For a given seed, toggling either auxiliary sensor preserves every sample of the other streams. Ground conditions, healthy fixes, fixed cadence and one IMU bound this result. The separate source-member ledger remains **44/222 (19.82%)**.

## Reproduce

Build Replay and install the decoder as described in [checkpoint 063](../063/README.md). From the PySR repository root run:

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
python benchmarks/ardupilot/aided_replay.py "$source_dir" /tmp/aided-baseline --seed 6400 --baseline
for seed in 6410 6411; do
    python benchmarks/ardupilot/aided_replay.py "$source_dir" "/tmp/aided-$seed" --seed "$seed" --frames 4000
done
python -m pytest -q benchmarks/ardupilot/test_imu_handoff.py
```

Each output directory contains the generated inputs, console logs, native observations and comparison. The next comparison must predict entry timing using the candidate's own state, then carry the position and velocity resets and delayed GPS fusion into subsequent frames. Feeding back the native mode bit would invalidate that timing test.
