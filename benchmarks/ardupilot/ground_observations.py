"""Numeric pressure arrivals and frozen height selection for ground alignment trials."""

import height_selection
import numpy as np
from cold_receiver import frozen

from pysr.recursive.expressions import Node


def packets(run, times, rng, horizons=None):
    # Fixed barometer source and no takeoff compensation. Under these settings
    # height selection does not depend on either trajectory's estimated height.
    n = len(times)
    rows = np.zeros((n, 21))
    rows[:, 0] = times
    rows[:, 1] = (times.astype(np.int64) - 40) % 2**32
    rows[:, 2] = times[(np.arange(n) // 8) * 8]
    rows[:, 3] = np.repeat(rng.normal(0, 0.08, (n + 7) // 8), 8)[:n]
    rows[:, 12] = 1.0
    rows[:, 20] = times
    start = (int(times[0]) - 80) % 2**32
    if horizons is not None:
        rows[:, 1] = horizons[0]
    native = run(rows, start, 0)
    if horizons is not None:
        rows[:, 1] = horizons[1]
    fitted = height_selection.predict(
        rows,
        start,
        0,
        frozen("051"),
        frozen("050"),
        variance_tree=Node.unpack(frozen("051", "variance-tree.json")),
    )
    return native, fitted
