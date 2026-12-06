"""Advance both reset posterior states through independent fast IMU trajectories."""

import continuous_imu as chain
import covariance_prediction as cov
import imu_schedule
import mixed_fusion
import numpy as np
import output_observer
import strapdown


class Replay:
    def __init__(self, source, inventory, out):
        self.native = (
            imu_schedule.oracle(source, inventory, out / "imu", feedback=True)[0],
            strapdown.oracle(source, inventory, out / "prop", dynamic_dt=True)[0],
            cov.oracle(source, inventory, out / "cov", dynamic_dt=True)[0],
            mixed_fusion.oracle(
                source, inventory, out / "fusion", motion=True, dynamic_dt=True
            )[0],
            output_observer.oracle(
                source, inventory, out / "observer", dynamic_dt=True
            )[0],
        )
        self.correction = mixed_fusion.MixedCorrection()
        wiring = chain.frozen("044", "wiring.json")
        schedule = chain.frozen("048")
        self.fitted = (
            lambda u, d, cb: imu_schedule.predict(u, d, schedule, cb),
            strapdown.predictor(chain.frozen("046")),
            cov.predictor(chain.frozen("045")),
            lambda x, p, z, r, f: self.correction.predict(x, p, z, r, f, wiring),
            output_observer.predictor(chain.frozen("047")),
        )
        self.attitude = np.asarray(chain.frozen("046")["matrix"])

    def prepare(self, rng):
        x, aux = strapdown.initial(rng)
        x[9:12] = rng.uniform(-0.001, 0.001, 3)
        x[15] = rng.uniform(-0.005, 0.005)
        aux[:9] = strapdown.qbasis(x[24:]) @ self.attitude
        _, _, buf, mem = output_observer.generate(rng)
        a = rng.normal(size=(24, 24))
        p = a @ a.T / 24
        scale = np.minimum(
            0.2, np.sqrt(0.1 * np.asarray(self.correction.caps) / p.diagonal())
        )
        p *= np.outer(scale, scale)
        return (x, aux, buf, mem), p

    def run(self, rng, base, now, earth, ref, got):
        x, aux, buf, mem = base
        n = 96
        rows = imu_schedule.stream(rng, n)
        rows[:, 6:8] = rows[:, 8:9] * rng.uniform(0.95, 1.05, (n, 2))
        rows[:, 10] = (rows[:, 10] - rows[0, 10] + int(now) + 1) % 2**32
        mode = rng.integers(0, 32, n)
        z = rng.normal(0, 4, (n, 6))
        noise = np.column_stack((rng.uniform(0.1, 4, (n, 3)), rng.uniform(1, 2, n)))

        def advance(posterior, stages, omega):
            states, p, _ = posterior
            b = buf.copy()
            b[:, 4:] = states[1:]
            start = x.copy()
            start[3:9] = states[0]
            return chain.trajectory(
                (start, aux, p, b, mem), (rows, omega, z, noise, mode), *stages
            )

        a = advance(ref, self.native, earth[0])
        b = advance(got, self.fitted, earth[1])
        errors = np.array(
            [np.max(np.abs(left - right), axis=1) for left, right in zip(a, b)]
        )
        return (
            errors.max(axis=1),
            int(np.sum(~np.all(errors <= 1e-9, axis=0))),
            int(a[0][:, 0].sum()),
        )
