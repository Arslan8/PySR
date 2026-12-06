# Recovering behavior from compiled ArduPilot functions

Checkpoint 001 pins the upstream [ArduCopter 4.5.7 tree](https://github.com/ArduPilot/ardupilot/tree/2a3dc4b7bf2507120f7378a7b2fde73185e0c325).
The host-native harness compiles unmodified C++ using the SITL board selection.
It calls actual library functions and feeds only input and output numbers to
the scalar recursive estimator. This harness runs separately from a simulated
vehicle and the earlier EKF flight-log experiment.

## Coverage ledger

| Task | Evidence at checkpoint 001 |
|---|---|
| Vector2 float squared length, dot and cross products | Three selected trees match the corresponding upstream single-return arithmetic trees under commutative operand swaps and a redundant float cast. |
| Five-slot float moving average | Predictions agree within tolerance at the second and fifth sample after explicit reset. State transitions and rollover are open. |
| ArduPilot EKF2 | Prior SITL work predicted one component of vertical velocity. Full estimator and version identification remain open. |
| Remaining system | Unassessed. The inventory lists source function definitions independently of recovery status. |

The inventory counted 21,986 definitions in 3,018 tracked C/C++-family
files. It scans the pinned git archive, including tests, headers and tools.
718 files had parser errors. Macros, build configuration, third-party
submodules, code generated during the build, and functional equivalence
across specializations require separate accounting. No percentage of all
algorithms follows from the function count.

Each scalar fit used 192 training and 96 selection rows, with 36 PySR
iterations split over three rounds. The frozen model was reloaded and tested
on 512 interpolation rows, 512 wider-range rows and zero, signed unit-basis
and constant-vector probes. The mixed absolute and relative tolerances were
both 2e-5. The source-tree comparison is a separate post-fit audit confined
to three float32 arithmetic bodies. It preserves operation grouping and has
no rules for approximating or flattening arithmetic.

## Reproduce and resume

Install the recursive PySR checkout, g++, and the inventory dependencies
`tree-sitter==0.25.2 tree-sitter-cpp==0.23.4 tree-sitter-c==0.24.1`.
Point ARDUPILOT_SOURCE at a clean checkout of ArduCopter 4.5.7.

```bash
python benchmarks/ardupilot/inventory.py --source "$ARDUPILOT_SOURCE" --revision 2a3dc4b7bf2507120f7378a7b2fde73185e0c325 --out ap-index
PYTHON_JULIACALL_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/ardupilot/run.py --source "$ARDUPILOT_SOURCE" --out ap-run
python benchmarks/ardupilot/compare_source.py --source "$ARDUPILOT_SOURCE" --run ap-run
```

Rerunning the same command loads the run manifest and skips tasks with
committed result files. Each task writes its model, metrics and log events.
Exceptions are logged and propagate. The repository checkpoint contains
the manifest, completed progress log, per-task metrics and structural audit.
