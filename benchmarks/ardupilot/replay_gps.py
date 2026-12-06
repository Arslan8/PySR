"""Candidate-side GPS queue and ground-to-absolute transition for native Replay."""

from collections import deque

import numpy as np
from aiding_reset import learned_bias
from cold_receiver import frozen
from gps_geometry import project_location


class GroundGPS:
    """One healthy receiver with vertical velocity, fixed accuracy and zero lever arm."""

    def __init__(self, arrivals):
        self.arrivals = dict(arrivals)
        self.first = min(self.arrivals)
        self.wait = frozen("054")["pass_age"]
        self.reset = frozen("056")
        self.geometry = frozen("053")
        self.origin = self.latest = self.delayed = None
        self.queue = deque(maxlen=5)
        self.ready = self.absolute = False
        self.entry = None
        self.horizontal = np.zeros(2)
        self.scale = 2.0

    def advance(self, now, horizon):
        fix = self.arrivals.get(now)
        if fix is not None:
            self.scale = 1.0 if self.absolute else 2.0
            if self.origin is None and now - self.first >= self.wait:
                self.origin = fix[3:5]
            if self.origin is not None:
                self.horizontal = project_location([*self.origin, *fix[3:5]], self.geometry)
                self.latest = (max(now - 65, horizon), np.array(fix[:3]), self.horizontal)
                self.queue.append(self.latest)
        self.ready = False
        while self.queue and self.queue[0][0] <= horizon:
            packet = self.queue.popleft()
            if horizon - packet[0] < 100:
                self.delayed = packet
                self.ready = True

    def control(self, frame, horizon, avg, tilt, yaw, state, cov, buf):
        if self.absolute or not (self.ready and tilt and yaw):
            return
        if not learned_bias(self.reset, cov.diagonal()[9:12], None, avg, True):
            return
        self.absolute = True
        self.entry = frame
        stamp, vel, pos = self.latest
        state[3:5] = vel[:2]
        state[6:8] = pos + self.reset["time_gain"] * vel[:2] * (horizon - stamp)
        for idx, variance in (([3, 4], float(np.float32(0.3))**2), ([6, 7], 1.0)):
            cov[idx, :] = cov[:, idx] = 0
            cov[idx, idx] = variance
        buf[:, 4:6] = state[3:5]
        buf[:, 7:9] = state[6:8]
