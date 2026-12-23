"""Optional two-stage second landing policy. Uses only encoders, pelvis IMU and the jump clock."""
from hashlib import sha256
from pathlib import Path

import numpy as np
from .driver import LOCATION
from .ros_player import Player as BasePlayer
from .contact import ContactDriver
from .sensor_balance import observation
from .cushion import Cushion, STOP

DEPENDS = ('contact.npz', 'rebound.npz', 'launch.npz', 'pitch.npz', 'second.npz',
           'third.npz', 'handoff.npz', 'sensor_balance.npz', 'model/manifest.json',
           'hybrid_fast.json', 'link.json', 'stride.json')


class Decision:
    def __init__(self, start, kind, cut, mean, scale, beta, bias, matrix, action):
        self.start = int(start)
        self.kind = str(kind)
        self.frames = (140, self.start - 3, self.start - 1, self.start)
        self.cut = float(cut)
        self.bias = float(bias)
        self.mean = np.asarray(mean, dtype=float)
        self.scale = np.asarray(scale, dtype=float)
        self.beta = np.asarray(beta, dtype=float)
        self.matrix = np.asarray(matrix, dtype=float)
        if (self.start != start or not 145 <= self.start <= 151 or
                self.kind not in ('linear', 'quad', 'poly') or not .15 <= self.cut <= 1.1 or
                self.mean.shape != (132,) or self.scale.shape != (132,) or
                self.beta.shape != ((264,) if self.kind == 'quad' else (132,)) or
                self.matrix.shape != ((132, 132) if self.kind == 'poly' else (0,))):
            raise ValueError('Invalid landing decision parameters')
        values = np.r_[self.mean, self.scale, self.beta, self.bias, self.matrix.ravel()]
        if not np.isfinite(values).all() or abs(values).max() > 150 or self.scale.min() < .009:
            raise ValueError('Invalid landing coefficients')
        self.motion = Cushion(self.start, action)

    def predict(self, samples):
        if not all(k in samples for k in self.frames):
            raise ValueError('Incomplete landing sensor history')
        x = np.concatenate([samples[k] for k in self.frames])
        if x.shape != (132,) or not np.isfinite(x).all():
            raise ValueError('Invalid landing samples')
        z = np.clip((x - self.mean) / self.scale, -4., 4.)
        if self.kind == 'poly':
            return float(z @ self.beta + self.bias + z @ self.matrix @ z)
        if self.kind == 'quad':
            z = np.r_[z, .8 * np.abs(z)]
        return float(1. / (1. + np.exp(-np.clip(z @ self.beta + self.bias, -40., 40.))))


class Support:
    def __init__(self, decisions):
        self.decisions = tuple(decisions)
        if not 1 <= len(self.decisions) <= 2 or sorted(self.decisions, key=lambda v: v.start) != list(self.decisions):
            raise ValueError('Invalid landing schedule')
        self.frames = sorted({k for d in decisions for k in d.frames})
        self.reset()

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            for name in DEPENDS:
                if str(f[name]) != sha256((Path(path).parent / name).read_bytes()).hexdigest():
                    raise ValueError('Incompatible landing policy')
            count = int(f['count'])
            if count not in (1, 2):
                raise ValueError('Invalid landing schedule')
            keys = ('start', 'kind', 'cut', 'mean', 'scale', 'beta', 'bias', 'matrix', 'action')
            return cls([Decision(*(f[f'{i}_{key}'] for key in keys)) for i in range(count)])

    def reset(self):
        self.samples = {}
        self.scores = [None] * len(self.decisions)
        self.mode = 0
        self.onset = None
        self.peak = 0.
        self.last = np.zeros(12)
        for d in self.decisions:
            d.motion.reset()

    @property
    def active(self):
        return self.mode != 0

    @property
    def score(self):
        return next((s for s in reversed(self.scores) if s is not None), None)

    def adjust(self, k, cmd, q, dq, gyro, rotation):
        if not self.active and k not in self.frames:
            return cmd
        if k >= STOP:
            return cmd
        z = observation(q, dq, gyro, rotation)
        if not np.isfinite(z).all() or not np.isfinite(q[:12]).all() or not np.isfinite(dq[:12]).all():
            raise ValueError('Invalid landing feedback')
        if not self.active:
            if not np.isfinite(gyro[2]) or k in self.samples:
                raise ValueError('Invalid landing history')
            self.samples[k] = np.r_[z.ravel(), q[:12], dq[:12], gyro[2]]
            for i, d in enumerate(self.decisions):
                if k != d.start:
                    continue
                self.scores[i] = d.predict(self.samples)
                if self.scores[i] >= d.cut:
                    self.mode = i + 1
                    self.onset = k
                    break
        if not self.active:
            return cmd
        motion = self.decisions[self.mode-1].motion
        result = motion.adjust(k, cmd, z, q, dq)
        self.peak = motion.peak
        self.last = motion.last
        return result


class SupportDriver(ContactDriver):
    def __init__(self, original, guard):
        super().__init__(delayed=original.delayed, handoff=original.handoff, balance=original.balance,
                         launch=original.launch, second=original.second, pitch=original.pitch,
                         third=original.third, rebound=original.rebound, contact=original.second_landing,
                         correct_step=original.correct_step, correct_landing=original.correct_landing)
        self.guard = guard

    def action(self, k, prev):
        if k == 0:
            self.guard.reset()
        cmd, target = super().action(k, prev)
        if self.n == 2 and self.delayed and self.guard.frames[0] <= k < STOP:
            cmd = self.guard.adjust(k, cmd, self.q, self.dq, self.imu.gyro, self.imu.rotation)
        return cmd, target


class Player(BasePlayer):
    def __init__(self, node, route):
        if route != 'hybrid_support':
            raise ValueError('Unknown second landing route')
        super().__init__(node, 'hybrid_contact')
        self.d = SupportDriver(self.d, Support.load(LOCATION / 'support.npz'))

    def advance(self):
        previous = self.last
        super().advance()
        if previous != self.last and self.d.n == 2:
            g = self.d.guard
            k = self.d.frame
            if k in (160, STOP-1) or any(k == rule.start for rule in g.decisions):
                self.node.log(f'[support] frame={k} mode={g.mode} peak_rad={g.peak:.6f} scores={g.scores}')
