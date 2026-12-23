"""Sensor-conditioned prediction during the first jump of the hybrid route."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from .gravity import GravityDriver
from .sensor_balance import observation

BEGIN, END = 117, 158
LIMIT = .065
BOUNDS = np.array([.30,.30,.12,.12,.12,.12,.06,.06])


class LaunchCorrection:
    def __init__(self, reference, weights):
        self.reference = np.asarray(reference, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        if (self.reference.shape != (END-BEGIN,4) or self.weights.shape != BOUNDS.shape
                or not np.isfinite(self.reference).all() or not np.isfinite(self.weights).all()
                or np.any(np.abs(self.weights) > BOUNDS) or np.max(abs(self.reference)) > 80):
            raise ValueError('Invalid first-jump correction')

    @classmethod
    def load(cls, path):
        base = Path(path).parent
        with np.load(path, allow_pickle=False) as z:
            for key, file in [('model','model/manifest.json'), ('balance','sensor_balance.npz'),
                              ('handoff','handoff.npz')]:
                if str(z[key]) != sha256((base/file).read_bytes()).hexdigest():
                    raise ValueError('Incompatible first-jump policy')
            return cls(z['reference'], z['weights'])

    def adjust(self, k, cmd, target, previous, q, dq, gyro, rotation):
        if not BEGIN <= k < END:
            return cmd
        if previous is None:
            raise ValueError('Missing first-jump history')
        obs = observation(q, dq, gyro, rotation)[0]
        error = (obs - self.reference[k-BEGIN]) / [.060, .8, .055, 1.5]
        if not np.isfinite(error).all():
            raise ValueError('Invalid first-jump observation')
        error = np.clip(error, -2., 2.)
        w = self.weights
        gain = (w[0] if k < 135 else w[1]) + w[2:6] @ error
        delta = np.clip(gain, -.05, .30) * (target - previous)
        if k >= 130:
            pitch = np.clip(error[0] + .5*error[1], -1., 1.)
            hip, ankle = min(1., (k-130)/6.) * pitch * w[6:]
            delta[[0, 6]] += hip
            delta[[4, 10]] += ankle
        fade = min(1., (END-k)/12.)
        return cmd + np.clip(fade*delta, -LIMIT, LIMIT)


class LaunchDriver(GravityDriver):
    def __init__(self, *, launch, **kwargs):
        super().__init__(**kwargs)
        self.launch = launch

    def action(self, k, prev):
        cmd, target = super().action(k, prev)
        if self.delayed and self.n == 1:
            cmd = self.launch.adjust(k, cmd, target, prev, self.q, self.dq,
                                     self.imu.gyro, self.imu.rotation)
        return cmd, target
