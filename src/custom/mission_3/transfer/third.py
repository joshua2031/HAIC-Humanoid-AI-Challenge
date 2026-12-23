"""Leg feedback from the crouch through recovery on the third jump."""
from hashlib import sha256
from pathlib import Path

import numpy as np
from .pitch import CombinedDriver
from .sensor_balance import observation

BEGIN, END = 104, 178
LIMIT = .065
SLEW = np.tile([.020, .015, .020, .020, .009, .009], 2)
BOUNDS = np.array([.14, .30, .30, .10, .10, .10, .10, .03, .03,
                   .06, .06, .06, .06, .04, .04])
SCALE = np.array([[.060, .8, .055, 1.5], [.050, .7, .050, 1.0]])
DEPENDENCIES = ('model/manifest.json', 'handoff.npz', 'sensor_balance.npz', 'launch.npz',
                'approach.json', 'second.npz', 'pitch.npz', 'hybrid_fast.json')


class ThirdCorrection:
    def __init__(self, reference, weights):
        self.reference = np.asarray(reference, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        if (self.reference.shape != (END-BEGIN, 2, 4) or not np.isfinite(self.reference).all()
                or np.max(abs(self.reference)) > 80 or self.weights.shape != BOUNDS.shape
                or not np.isfinite(self.weights).all() or np.any(abs(self.weights) > BOUNDS)):
            raise ValueError('Invalid third-jump feedback')
        self.reset()

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            for name in DEPENDENCIES:
                if str(z[name]) != sha256((Path(path).parent/name).read_bytes()).hexdigest():
                    raise ValueError('Incompatible third-jump feedback')
            return cls(z['reference'], z['weights'])

    def reset(self):
        self.last = np.zeros(12)
        self.peak = 0.

    def adjust(self, k, cmd, target, previous, q, dq, gyro, rotation):
        if not BEGIN <= k < END:
            return cmd
        if k == BEGIN:
            self.reset()
        if previous is None:
            raise ValueError('Missing third-jump history')
        sensed = observation(q, dq, gyro, rotation)
        error = (sensed - self.reference[k-BEGIN]) / SCALE
        if not np.isfinite(error).all():
            raise ValueError('Invalid third-jump observation')
        pitch, roll = np.clip(error, -2., 2.)
        w = self.weights
        gain = w[0 if k < 117 else 1 if k < 135 else 2] + w[3:7] @ pitch
        # Anticipate leg targets during rapid motion. Fade out the lead at contact.
        lead = min(1., max(0., (158-k)/12.))
        delta = lead * np.clip(gain, -.08, .30) * (target[:12] - previous[:12])
        if k < 117:
            hp, ap = w[7:9]
        elif k < 148:
            hp, ap = w[9:11] * min(1., max(0., (k-129)/6.))
        else:
            hp, ap = w[11:13]
        forward = np.clip(pitch[0] + .5*pitch[1], -1., 1.)
        side = np.clip(roll @ [1., .5, .20, .10], -1., 1.)
        delta[[0, 6]] += hp * forward
        delta[[4, 10]] += ap * forward
        delta[[1, 7]] += w[13] * side
        delta[[5, 11]] += w[14] * side
        if not np.isfinite(delta).all():
            raise ValueError('Invalid third-jump command')
        fade = min(1., (k-BEGIN+1)/5., (END-k)/14.)
        wanted = fade * np.clip(delta, -LIMIT, LIMIT)
        self.last += np.clip(wanted-self.last, -SLEW, SLEW)
        self.peak = max(self.peak, float(np.max(abs(self.last))))
        out = cmd.copy()
        out[:12] += self.last
        return out


class ThirdDriver(CombinedDriver):
    def __init__(self, *, third, **kwargs):
        super().__init__(**kwargs)
        self.third = third

    def action(self, k, prev):
        cmd, target = super().action(k, prev)
        if self.delayed and self.n == 3:
            cmd = self.third.adjust(k, cmd, target, prev, self.q, self.dq,
                                    self.imu.gyro, self.imu.rotation)
        return cmd, target
