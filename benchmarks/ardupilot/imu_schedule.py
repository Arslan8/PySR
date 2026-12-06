"""Recover native IMU batching and compare complete delayed-sample histories."""

import argparse
import ctypes as ct
import gzip
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import output_observer
from covariance_input import definition
from height_gate_attitude import CHECKS
from mixed_fusion import MixedCorrection
from native import compile_library
from run import SOURCE_REV
from strapdown import ATOL, qbasis


def build_oracle(
    source, inventory, out, *, feedback=False, bootstrap=False, packet_handoff=False
):
    if json.loads((inventory / "inventory.json").read_text())["commit"] != SOURCE_REV:
        raise ValueError("unexpected inventory revision")
    with gzip.open(inventory / "functions.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    names = [
        "readIMUData()",
        "learnInactiveBiases(void)",
        "updateTimingStatistics(void)",
        "readDeltaAngle(uint8_t ins_index, Vector3F &dAng, ftype &dAng_dt)",
        "readDeltaVelocity(uint8_t ins_index, Vector3F &dVel, ftype &dVel_dt)",
        "correctDeltaAngle(Vector3F &delAng, ftype delAngDT, uint8_t gyro_index)",
        "correctDeltaVelocity(Vector3F &delVel, ftype delVelDT, uint8_t accel_index)",
    ]
    if bootstrap:
        names += ["InitialiseFilterBootstrap(void)", "StoreOutputReset()"]
    members = []
    for sig in ["NavEKF2_core::" + n for n in names] + [
        "wrap_PI(const ftype radian)",
        "wrap_2PI(const ftype radian)",
    ]:
        (row,) = [r for r in rows if r["signature"] == sig]
        members.append(definition(source, row).decode())
    (clamp,) = [
        r
        for r in rows
        if r["path"] == "libraries/AP_Math/AP_Math.cpp"
        and r["signature"].startswith("constrain_value_line(")
    ]
    root = source / "libraries"
    header = (root / "AP_NavEKF2/AP_NavEKF2_core.h").read_text().splitlines()
    timing = (root / "AP_NavEKF/AP_Nav_Common.h").read_text().splitlines()
    text = Path(__file__).with_suffix(".cpp.in").read_text()
    extra = {}
    if bootstrap:
        parts = (
            Path(__file__)
            .with_name("bootstrap.cpp.in")
            .read_text()
            .split("// SECTION\n")
        )
        extra = dict(zip(("PREAMBLE", "DAL", "CORE", "SEQUENCE"), parts, strict=True))
        extra["RESET"] = (
            "void reset_history(const imu_elements &e){ekf_imu_buffer::reset_history(&e); }\n"
        )
        extra["CORE"] += (
            "\n".join(header[419:424])
            + """
            output_elements storedOutput[255], outputDataNew, outputDataDelayed;
        """
        )
    for k, v in {
        **{
            key: extra.get(key, "")
            for key in ("PREAMBLE", "DAL", "CORE", "SEQUENCE", "RESET")
        },
        "CALLBACK_ARG": ",bool (*after)(unsigned)" if feedback else "",
        "AFTER_SAMPLE": "\n        if(!after(j))return false;" if feedback else "",
        "MEMBERS": "\n".join(members),
        "CLAMP": definition(source, clamp).decode(),
        "STATE": "\n".join(header[401:413]),
        "IMU": "\n".join(header[425:434]),
        "TIMING": "\n".join(timing[70:81]),
        "TARGET": header[53],
    }.items():
        text = text.replace("@" + k + "@", v)
    if packet_handoff:
        if not bootstrap:
            raise ValueError("packet handoff needs the startup members")
        text += Path(__file__).with_name("imu_handoff.cpp.in").read_text()
    out.mkdir(exist_ok=True, parents=True)
    wrapper = out / "imu.cpp"
    wrapper.write_text(text)
    units = tuple(
        "AP_Math/" + n + ".cpp" for n in ("vector2", "vector3", "matrix3", "quaternion")
    ) + ("AP_NavEKF/EKF_Buffer.cpp",)
    bind = compile_library(
        source,
        out,
        units,
        wrapper.resolve(),
        extra_flags=(
            "-DAP_INTERNALERROR_ENABLED=0",
            "-DAPM_BUILD_DIRECTORY=APM_BUILD_ArduCopter",
        ),
    )
    return bind, hashlib.sha256(text.encode()).hexdigest()


def oracle(source, inventory, out, *, feedback=False):
    bind, digest = build_oracle(source, inventory, out, feedback=feedback)
    ptr = np.ctypeslib.ndpointer(np.float64, ndim=2, flags="C_CONTIGUOUS")
    callback = ct.CFUNCTYPE(ct.c_bool, ct.c_uint)
    fn = bind(
        "sequence",
        ct.c_bool,
        ptr,
        ct.c_uint,
        ct.c_uint,
        ptr,
        *([callback] if feedback else []),
    )

    def observe(u, depth, after=None):
        u = np.ascontiguousarray(u, dtype=float)
        if u.ndim != 2 or u.shape[1] != 18 or not 1 <= depth <= 255:
            raise ValueError("expected rows of 18 channels and a valid ring size")
        y = np.empty((len(u), 52 + 9 * depth))
        if feedback != (after is not None):
            raise ValueError("feedback callback does not match compiled oracle")
        errors = []

        def dispatched(i):
            try:
                after(i, y[i])
                return True
            except BaseException as exc:  # noqa: BLE001 - rethrow after exiting the C callback
                errors.append(exc)
                return False

        if not fn(u, len(u), depth, y, *([callback(dispatched)] if feedback else [])):
            if errors:
                raise errors[0]
            raise MemoryError("native ring allocation")
        return y

    return observe, digest


def stream(rng, n):
    u = np.empty((n, 18))
    u[:, :6] = rng.uniform(-0.08, 0.08, (n, 6))
    u[:, 6:8] = rng.uniform(0.0002, 0.015, (n, 2))
    u[::19, 6] = -0.01
    u[::23, 7] = 0.15
    u[:, 8] = rng.uniform(0.001, 0.009, n)
    u[:, 9] = rng.integers(0, 2, n)
    u[:, 10] = (2**32 - 100 + np.cumsum(np.maximum(1, np.rint(u[:, 8] * 1000)))) % 2**32
    u[:, 11:14] = rng.uniform(-0.002, 0.002, (n, 3))
    u[:, 14:17] = rng.uniform(0.95, 1.05, (n, 3))
    u[:, 17] = rng.uniform(-0.02, 0.02, n)
    return u


def fit(observe):
    rng = np.random.default_rng(4800)

    def threshold(frames, permission):
        # Advance without triggering, then vary only the final sample's loop period.
        probe = stream(rng, frames)
        probe[:, 8:10] = 0.001, False
        probe[-1, 9] = permission
        lo, hi = np.array([0.001, 0.05], np.float32).view(np.uint32).astype(int)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            probe[-1, 8] = np.array(mid, np.uint32).view(np.float32)
            if observe(probe, 4)[-1, 0]:
                hi = mid
            else:
                lo = mid
        return float(np.array(hi, np.uint32).view(np.float32))

    forced = threshold(1, False)
    one, two = threshold(1, True), threshold(2, True)
    # dt * (frames + offset) >= target; identify small rational ratios
    # relative to the measured forced threshold to resolve float32 quantization.
    target = 1 / (1 / two - 1 / one)
    fraction = float(Fraction(target / forced).limit_denominator(32))
    offset = float(Fraction(target / one - 1).limit_denominator(32))
    u = stream(rng, 512)
    y = observe(u, 4)
    a = []
    b = []
    for i in np.flatnonzero(y[1:, 0]) + 1:
        packet = y[i, 52:].reshape(4, 9)[int(y[i, 2])]
        a.append([y[i - 1, 4], min(packet[6:8].mean(), float(np.float32(forced * 5)))])
        b.append(y[i, 4])
    smoothing = np.linalg.lstsq(a, b, rcond=None)[0].astype(np.float32).astype(float)
    return {
        "forced": forced,
        "permitted": forced * fraction,
        "frame_offset": offset,
        "interval_limits": [float(y[:, 12].min()), float(y[:, 13].max())],
        "smoothing": smoothing.tolist(),
    }


def predict(
    u, depth, m, after=None, *, startup_history=False, hold_startup_clock=False
):
    rotation = MixedCorrection()
    matrix = json.loads((CHECKS / "046/model.json").read_text())["matrix"]
    ring = np.zeros((depth, 9))
    acc = np.zeros(9)
    delayed = np.zeros(9)
    q = np.array([1.0, 0, 0, 0])
    corr = np.zeros(6)
    timing = np.zeros(9)
    frames = young = old = 0
    filled = False
    bootstrap_ready = False
    avg = 0.01
    result = []
    for i, row in enumerate(u):
        sample = np.r_[row[:8].astype(np.float32).astype(float), row[10]]
        if hold_startup_clock and not bootstrap_ready:
            sample[8] = u[0, 10]
        sample[6:8] = np.clip(sample[6:8], *m["interval_limits"])
        dt = float(np.float32(row[8]))
        frames += 1
        mag = np.linalg.norm(sample[:3])
        if mag >= np.finfo(np.float32).eps:
            q = rotation.multiply(
                q,
                np.r_[
                    np.cos(rotation.rate * mag),
                    np.sin(rotation.rate * mag) * sample[:3] / mag,
                ],
            )
        q /= np.linalg.norm(q)
        acc[3:6] += (qbasis(q) @ matrix).reshape(3, 3).T @ sample[3:6]
        acc[6:8] += sample[6:8]
        update = bool(
            (dt * frames >= m["permitted"] - m["frame_offset"] * dt and row[9])
            or dt * frames >= m["forced"]
        )
        if update:
            length = np.linalg.norm(q[1:])
            acc[:3] = q[1:]
            if length >= np.finfo(np.float32).eps:
                ang = 2 * np.arctan2(length, q[0])
                if ang > np.pi:
                    ang -= 2 * np.pi
                acc[:3] *= ang / length
            acc[8] = sample[8]
            young = (young + 1) % depth
            old = (young + 1) % depth
            filled |= old == 0
            ring[young] = acc
            avg = m["smoothing"][0] * avg + m["smoothing"][1] * np.clip(
                acc[6:8].mean(), 0, float(np.float32(m["forced"] * 5))
            )
            frames = 0
            acc[:8] = 0
            q = np.array([1.0, 0, 0, 0])
            delayed = ring[old].copy()
            delayed[6:8] = np.maximum(delayed[6:8], float(np.float32(0.1)) * avg)
            corr[:3] = delayed[:3] * row[14:17] - row[11:14] * (delayed[6] / avg)
            corr[3:] = delayed[3:6]
            corr[5] -= row[17] * delayed[7] / avg
            values = np.array([dt, avg, *delayed[6:8]], np.float32)
            timing[1::2] = np.minimum(timing[1::2], values) if timing[0] else values
            timing[2::2] = np.maximum(timing[2::2], values) if timing[0] else values
            timing[0] += 1
        bootstrap_ready = i > 0 and filled
        if startup_history and i == 0:
            ring[:] = sample
            delayed = sample.copy()
        result.append(
            np.r_[
                update,
                frames,
                young,
                old,
                avg,
                filled,
                sample,
                delayed,
                acc,
                q,
                corr,
                timing,
                ring.ravel(),
            ]
        )
        if after is not None:
            after(i, result[-1])
    return np.asarray(result)


def assess(observe, m):
    rng = np.random.default_rng(4801)
    reports = []
    for depth in [1, 4, 13]:
        counts = np.zeros(4, dtype=int)
        worst = 0.0
        first = None
        for ep in range(16):
            u = stream(rng, 192)
            a = observe(u, depth)
            b = predict(u, depth, m)
            exact = [0, 1, 2, 3, 5, 14, 23, 32, 43, *range(60, a.shape[1], 9)]
            for i in range(len(u)):
                error = np.max(np.abs(a[i] - b[i]))
                worst = max(worst, error)
                counts += np.array(
                    [
                        1,
                        a[i, 0],
                        a[i, 0] and not u[i, 9],
                        error > ATOL or not np.array_equal(a[i, exact], b[i, exact]),
                    ],
                    int,
                )
                if first is None and (
                    error > ATOL or not np.array_equal(a[i, exact], b[i, exact])
                ):
                    first = {
                        "episode": ep,
                        "sample": i,
                        "column": int(np.argmax(np.abs(a[i] - b[i]))),
                        "error": error,
                    }
        reports.append(
            {
                "depth": depth,
                "calls_updates_forced_failed": counts.tolist(),
                "max_error": worst,
                "first_failure": first,
            }
        )
    return reports


def gate_edges(observe, m):
    rng = np.random.default_rng(4803)
    cases = errors = 0
    for n in range(1, 13):
        for permitted in (False, True):
            edge = np.float32(
                m["permitted"] / (n + m["frame_offset"])
                if permitted
                else m["forced"] / n
            )
            for period in [
                np.nextafter(edge, np.float32(0)),
                edge,
                np.nextafter(edge, np.float32(np.inf)),
            ]:
                u = stream(rng, n)
                u[:, 8:10] = 0.0001, False
                u[-1, 8:10] = period, permitted
                a, b = observe(u, 4), predict(u, 4, m)
                errors += int(not np.array_equal(a[:, 0], b[:, 0]))
                cases += 1
    return {"cases": cases, "mismatches": errors}


def scheduled_observer(observe, m, source, inventory, out):
    native, digest = output_observer.oracle(
        source, inventory, out / "observer", dynamic_dt=True
    )
    fitted = output_observer.predictor(
        json.loads((CHECKS / "047/model.json").read_text())
    )
    rng = np.random.default_rng(4802)
    worst = np.zeros(4)
    failures = 0
    updates = 0
    first = None
    for episode in range(24):
        u = stream(rng, 192)
        native_trace, fitted_trace = observe(u, 4), predict(u, 4, m)
        _, _, ba, sa = output_observer.generate(rng)
        bb, sb = ba.copy(), sa.copy()
        for j, row in enumerate(u):
            x, _, _, _ = output_observer.generate(rng)
            x[9:12], x[12:15], x[15] = row[11:14], row[14:17], row[17]

            def inputs(t, x, loop_dt):
                new = t[6:15]
                imu = np.r_[
                    new[:8],
                    np.zeros(3),
                    x[9:12],
                    x[15],
                    np.float32(loop_dt),
                    1.0,
                    25.0,
                    t[4],
                ]
                now = int(new[8])
                return imu, (
                    int(t[2]),
                    int(t[3]),
                    now,
                    (now - int(t[23])) % 2**32,
                    bool(t[0]),
                )

            ua, ia = inputs(native_trace[j], x, row[8])
            ub, ib = inputs(fitted_trace[j], x, row[8])
            updates += ia[-1]
            ba, sa = native(x, ua, ba, sa, *ia)
            bb, sb = fitted(x, ub, bb, sb, *ib)
            errors = [
                np.max(np.abs(ba[0] - bb[0])),
                np.max(np.abs(ba[1] - bb[1])),
                np.max(np.abs(ba[2:] - bb[2:])),
                np.max(np.abs(sa - sb)),
            ]
            worst = np.maximum(worst, errors)
            if ia != ib or not np.all(np.array(errors) <= ATOL):
                failures += 1
                if first is None:
                    first = {"episode": episode, "step": j, "errors": errors}
    return {
        "seed": 4802,
        "episodes": 24,
        "steps": 192,
        "updates": updates,
        "failed_steps": failures,
        "first_failure": first,
        "max_abs_current_delayed_history_aux": worst.tolist(),
        "wrapper_sha256": digest,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["source", "inventory", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    observe, digest = oracle(args.source, args.inventory, args.out)
    path = args.out / "model.json"
    if not args.replay:
        path.write_text(json.dumps(fit(observe), indent=2) + "\n")
    m = json.loads(path.read_text())
    report = {
        "revision": SOURCE_REV,
        "wrapper_sha256": digest,
        "seed": 4801,
        "atol": ATOL,
        "gate_edges": gate_edges(observe, m),
        "streams": assess(observe, m),
        "observer": scheduled_observer(
            observe, m, args.source, args.inventory, args.out
        ),
    }
    dest = args.out / "results.json"
    if args.replay:
        if json.loads(dest.read_text()) != report:
            raise RuntimeError("replay differs")
    else:
        dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
