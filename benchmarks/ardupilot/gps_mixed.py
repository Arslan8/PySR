"""Connect delayed receiver geometry, antenna correction, height selection and fusion."""

import gps_arrivals
import gps_geometry
import numpy as np


def episode(rng, clocks):
    start, warm, raw = gps_arrivals.receiver_episode(rng, clocks)
    lat = int(rng.integers(-890000000, 890000000))
    lon = int(
        rng.choice([-1799999998, 1799999998, rng.integers(-1800000000, 1800000000)])
    )
    fixed = [lat, lon, lat, lon, 0, 0, 0]
    warm = np.column_stack((warm, np.tile(fixed, (len(warm), 1))))
    raw = np.column_stack((raw, np.tile(fixed, (len(raw), 1))))
    warm[:, [10, 12, 14]] = 1
    raw[:, [10, 12, 14]] = 1
    warm[:, 16:18] = raw[:, 16:18] = 0.5
    warm[:, [11, 13, 15]] = [0.5, 1, 1.5]
    # One spatial payload per message. Include both ordinary fixes and outliers.
    prev = warm[-1, 2]
    for i in range(len(raw)):
        if raw[i, 2] != prev:
            jitter = rng.choice([40, 100, 2000])
            dx, dy = rng.integers(-jitter, jitter + 1, 2)
            v = rng.normal(0, 1, 3) * rng.choice([1.0, 1.0, 4.0])
            fixed = [
                lat,
                lon,
                lat + dx,
                (lon + dy + 1800000000) % 3600000000 - 1800000000,
                *v,
            ]
            prev = raw[i, 2]
        raw[i, 21:] = fixed
    antenna = rng.uniform(-0.6, 0.6, 3)
    accel = rng.uniform(-0.12, 0.12, 3)
    return start, warm, raw, antenna, accel


class MixedSelector:
    def __init__(
        self, data, height, correct, *, reader=None, models=None, ignore_offset=False
    ):
        self.start, warm, self.raw, self.antenna, self.accel = data
        self.height = height
        self.outputs = height.outputs
        self.correct = correct
        self.ignore_offset = ignore_offset
        self.reader = reader
        self.ratios = np.zeros(2)
        self.log = []
        self.cold = self.raw.shape[1] == 39
        self.origins = []
        if reader:
            initial = reader(warm, self.start)
            if self.cold:
                self.origins.extend(initial[:, 25:])
        else:

            def rows():
                yield from warm
                while True:
                    yield self.current

            self.packets = gps_arrivals.predicted_packets(rows(), self.start, *models)
            for _ in warm:
                value = next(self.packets)
                if self.cold:
                    self.origins.append(value[25:])

    def measurement(self, i, imu, down, matrix, current_down):
        self.current = self.raw[i].copy()
        self.current[1] = imu[8]
        self.current[18:20] = self.ratios
        if self.cold:
            self.current[35:37] = [down, current_down]
        if self.reader:
            rx = self.reader(self.current[None, :], self.start, reset=False)[0]
        else:
            rx = next(self.packets)
        if self.cold:
            self.origins.append(rx[25:])
        ready = bool(rx[17])
        vel = ready and self.current[6] <= 1
        g = gps_geometry.baseline()
        g[4:8] = [*rx[20:23], rx[19]]
        if ready and imu[6] <= 0:
            raise ValueError("GPS packet without a positive delayed IMU interval")
        if ready and not self.ignore_offset:
            g[8:14] = np.r_[self.antenna, self.accel]
            g[14:19] = [*imu[:3], imu[6], vel]
        g[19:] = matrix
        obs = self.correct(g, rx[23:25])
        self.height.rows[i, [5, 6, 7, 8, 9, 10, 11, 18]] = [
            rx[0],
            rx[25] if self.cold else 1,
            rx[13],
            ready,
            -obs[5],
            rx[6],
            0.5,
            rx[8],
        ]
        z, hvar, mode = self.height(i, imu[8], down)
        if ready:
            z[3:5] = obs[3:5]
            if vel:
                z[:3] = obs[:3]
        mode |= (2 if ready else 0) | (1 if vel else 0) | (8 if rx[8] else 0)
        if self.current[6] > 0 or not self.current[8]:
            mode |= 128  # Native velocity consistency test uses only N/E.
        if self.height.rows[i, 4] == 2:
            mode |= 256  # GPS primary height inhibits the separate bad-IMU test.
        self.log.append(np.r_[rx[:25], obs, self.ratios, mode])
        return z, np.array([rx[4], rx[5], hvar, rx[7]]), mode

    def feedback(self, d, mode):
        if mode & 1:
            self.ratios[0] = d[12]
        if mode & 2:
            self.ratios[1] = d[13]
