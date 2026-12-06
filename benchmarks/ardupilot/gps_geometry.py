"""Recover local position projection and antenna correction from pinned native calls."""

import argparse
import gzip
import json
import math
from pathlib import Path

import mixed_fusion
import numpy as np
from covariance_input import definition
from height_fusion_input import sample
from native import compile_library
from run import SOURCE_REV

from pysr.recursive.bilinear import BilinearMap, fit_bilinear_callable

HERE = Path(__file__).parent
ATOL = 1e-9


def location_definitions(lookup):
    signatures = [
        "Location::Location()",
        "Location::zero(void)",
        "Location::longitude_scale(int32_t lat)",
        "Location::diff_longitude(int32_t lon1, int32_t lon2)",
        "Location::get_distance_NE_ftype(const Location &loc2) const",
    ]
    return [lookup(s) for s in signatures]


def oracle(source, inventory, out):
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as stream:
        entries = list(map(json.loads, stream))

    def lookup(signature):
        (row,) = [r for r in entries if r["signature"] == signature]
        return definition(source, row).decode(), row["body_hash"]

    parts = location_definitions(lambda sig: lookup(sig)[0])
    body, digest = lookup(
        "NavEKF2_core::CorrectGPSForAntennaOffset(gps_elements &gps_data) const"
    )
    out.mkdir(parents=True, exist_ok=True)
    wrapper = out / "geometry.cpp"
    wrapper.write_text(
        Path(__file__)
        .with_suffix(".cpp.in")
        .read_text()
        .replace("@LOCATION@", "\n".join(parts))
        .replace("@ANTENNA@", body)
    )
    bind = compile_library(
        source,
        out,
        ("AP_Math/vector3.cpp", "AP_Math/matrix3.cpp"),
        wrapper.resolve(),
        extra_flags=(
            "-DAP_INTERNALERROR_ENABLED=0",
            "-DAPM_BUILD_DIRECTORY=APM_BUILD_ArduCopter",
        ),
    )
    arr = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")
    fn = bind("geometry", None, arr, arr, arr)

    def run(row, stored_position=None):
        row = np.ascontiguousarray(row, dtype=float)
        if row.shape != (28,) or row[17] <= 0:
            raise ValueError("expected 28 inputs and positive angular interval")
        y = np.empty(8)
        pos = (
            np.empty(0)
            if stored_position is None
            else np.ascontiguousarray(stored_position, dtype=float)
        )
        if pos.shape not in ((0,), (2,)):
            raise ValueError("expected two position channels")
        fn(row, y, np.r_[float(pos.size != 0), pos])
        return y

    return run, digest


def baseline():
    r = np.zeros(28)
    r[17] = 1
    r[19:] = np.eye(3).ravel()
    return r


def fit(run):
    def project(matrix, lever):
        r = baseline()
        r[19:] = matrix
        r[8:11] = lever
        return -run(r)[3:6]

    def rotation(rate, lever):
        r = baseline()
        r[14:17] = rate
        r[8:11] = lever
        r[18] = 1
        return -run(r)[:3]

    projection = fit_bilinear_callable(project, (9, 3), random_state=5300)
    angular = fit_bilinear_callable(rotation, (3, 3), random_state=5301)
    if projection is None or angular is None:
        raise ValueError("bilinear family failed")
    r = baseline()
    r[2] = 1
    metres = run(r)[6]
    r[0] = r[2] = 900000000
    r[3] = 1
    minimum = run(r)[7] / metres
    r[0] = r[2] = 450000000
    angle = math.acos(run(r)[7] / metres) / r[0]
    r = baseline()
    r[1] = 1800000000
    r[3] = -1799999999
    wrap = round(run(r)[7] / metres - (r[3] - r[1]))
    # Exponent sweep on the actual correction return guard.
    cut = None
    for power in range(-55, 0):
        r = baseline()
        r[8] = 2.0**power
        if run(r)[3] != 0:
            cut = r[8]
            break
    if cut is None:
        raise ValueError("offset threshold unresolved")
    return {
        "project": projection.pack(),
        "angular": angular.pack(),
        "metres_per_unit": metres,
        "latitude_angle": angle,
        "longitude_period": wrap,
        "minimum_scale": minimum,
        "offset_cut": cut,
    }


def project_location(coords, model):
    lat, lon, lat2, lon2 = map(int, coords)
    delta = lon2 - lon
    period = model["longitude_period"]
    if delta > period // 2:
        delta -= period
    elif delta < -period // 2:
        delta += period
    metres = model["metres_per_unit"]
    east = (
        delta
        * metres
        * max(
            model["minimum_scale"],
            math.cos(int((lat + lat2) / 2) * model["latitude_angle"]),
        )
    )
    return np.array([(lat2 - lat) * metres, east])


def predictor(model, *, ignore_offset=False):
    project = BilinearMap.unpack(model["project"])
    angular = BilinearMap.unpack(model["angular"])

    def run(r, stored_position=None):
        loc = (
            project_location(r[:4], model)
            if stored_position is None
            else np.asarray(stored_position)
        )
        z = np.r_[r[4:7].astype(np.float32).astype(float), loc, -r[7]]
        lever = r[8:11].astype(np.float32).astype(float) - r[11:14]
        if not ignore_offset and np.any(np.abs(lever) >= model["offset_cut"]):
            z[3:] -= project(r[19:], lever)
            if r[18]:
                z[:3] -= project(r[19:], angular(r[14:17] * (1 / r[17]), lever))
        return np.r_[z, loc]

    return run


def row(rng, i):
    r = baseline()
    lat = int(rng.integers(-899990000, 899990000))
    lon = int(
        rng.choice([1799999998, -1799999998, rng.integers(-1800000000, 1800000000)])
    )
    dlat, dlon = rng.integers(-5000, 5000, 2)
    r[:4] = [lat, lon, lat + dlat, (lon + dlon + 1800000000) % 3600000000 - 1800000000]
    r[4:17] = rng.normal(0, 1, 13)
    r[14:17] *= 0.05
    if i % 6 == 0:
        r[11:14] = r[8:11].astype(np.float32)
    if i % 6 == 1:
        r[8:14] = 0
        r[8] = rng.choice(
            [2.0**-24, 2.0**-23, np.nextafter(np.float32(2.0**-23), np.float32(0))]
        )
    r[17] = rng.uniform(0.004, 0.03)
    r[18] = i % 2
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    r[19:] = q.ravel()
    return r


def boundary_checks(run, pred, cut):
    offsets = []
    for n in (-cut, cut):
        for value in (np.nextafter(n, -np.inf), n, np.nextafter(n, np.inf)):
            r = baseline()
            # Put the near-boundary value on the double precision IMU side.
            r[11] = -value
            offsets.append(r)
    for lat in (-900000000, -894270327, 0, 894270327, 900000000):
        for lon in (-1800000000, -1799999999, 0, 1799999999, 1800000000):
            r = baseline()
            r[:4] = [lat, 0, lat, lon]
            offsets.append(r)
    worst = 0.0
    first = None
    for row in offsets:
        native = run(row)
        fitted = pred(row)
        err = float(np.max(np.abs(native - fitted)))
        worst = max(worst, err)
        if err > ATOL and first is None:
            first = {
                "input": row.tolist(),
                "native": native.tolist(),
                "fitted": fitted.tolist(),
            }
    return {"cases": len(offsets), "max_error": worst, "first_failure": first}


def evaluate(run, model, native_fusion):
    rng = np.random.default_rng(5302)
    pred = predictor(model)
    control = predictor(model, ignore_offset=True)
    correction = mixed_fusion.MixedCorrection()
    wiring = json.loads((HERE / "checkpoints/044/wiring.json").read_text())
    bad = wrong = passed = wraps = 0
    worst = np.zeros(4)
    first = example = None
    for ep in range(32):
        state, p, *_ = sample(rng, "nominal")
        q = rng.normal(size=4)
        scale = np.minimum(
            1, np.sqrt(0.25 * np.asarray(correction.caps) / p.diagonal())
        )
        a = b = (np.r_[state, q / np.linalg.norm(q)], p * np.outer(scale, scale))
        for i in range(128):
            r = row(rng, i)
            # Include nearby fixes and small velocities to exercise passing gates.
            if i % 4 < 2:
                r[2:4] = r[:2] + rng.integers(-80, 80, 2)
                r[3] = (r[3] + 1800000000) % 3600000000 - 1800000000
                r[14:17] *= 0.1
            wraps += int(abs(r[1] - r[3]) > 1800000000)
            native = run(r)
            fitted = pred(r)
            noise = np.r_[rng.uniform(0.3, 3, 3), 1.0]
            mode = 2 + 4 + int(r[18]) * 9
            xa, pa, da = native_fusion(*a, native[:6], noise, mode)
            xb, pb, db = correction.predict(*b, fitted[:6], noise, mode, wiring)
            a, b = (xa, pa), (xb, pb)
            err = np.array(
                [
                    np.abs(native - fitted).max(),
                    np.abs(xa - xb).max(),
                    np.abs(pa - pb).max(),
                    np.abs(da - db).max(),
                ]
            )
            worst = np.maximum(worst, err)
            passed += int(np.all(da[15:18]))
            wrong += int(np.max(np.abs(native - control(r))) > ATOL)
            if not np.all(err <= ATOL) or not np.array_equal(da[15:25], db[15:25]):
                bad += 1
                if first is None:
                    first = {"episode": ep, "frame": i, "errors": err.tolist()}
            if example is None and np.all(da[15:18]) and r[18]:
                example = {
                    "episode": ep,
                    "frame": i,
                    "native": native.tolist(),
                    "fitted": fitted.tolist(),
                }
    return {
        "boundaries": boundary_checks(run, pred, model["offset_cut"]),
        "frames": 4096,
        "failed": bad,
        "first_failure": first,
        "worst": worst.tolist(),
        "passed_all_groups": passed,
        "ignore_offset_errors": wrong,
        "date_line_crossings": wraps,
        "example": example,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inventory", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    run, digest = oracle(args.source, args.inventory, args.out / "native")
    fuse, fd = mixed_fusion.oracle(args.source, args.inventory, args.out / "fusion")
    path = args.out / "model.json"
    if not args.replay:
        path.write_text(json.dumps(fit(run), indent=2) + "\n")
    result = {
        "revision": SOURCE_REV,
        "antenna_sha256": digest,
        "fusion_sha256": fd,
        **evaluate(run, json.loads(path.read_text()), fuse),
    }
    target = args.out / "results.json"
    if args.replay:
        if result != json.loads(target.read_text()):
            raise ValueError("changed replay")
    else:
        target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    if result["failed"] or result["boundaries"]["first_failure"]:
        raise SystemExit(1)
