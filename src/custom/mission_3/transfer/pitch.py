"""Backward pitch recovery from the pelvis IMU and leg encoders after jump two."""
from hashlib import sha256
from pathlib import Path

import numpy as np
from .launch import LaunchDriver
from .second import SecondDriver
from .sensor_balance import observation

BEGIN, END = 158, 218
LIMIT = .085
BOUNDS = np.array([.16, .16, .10, .10, .10, .10] * 2)
SCALE = np.array([.13, 1.1, .12, 1.6])
DEPENDENCIES = ('model/manifest.json', 'handoff.npz', 'sensor_balance.npz', 'launch.npz',
                'approach.json', 'second.npz')


class PitchCorrection:
    def __init__(self, reference, weights, onset):
        self.onset = float(onset)
        if not 0. < self.onset <= .4:
            raise ValueError('Invalid pitch recovery onset')
        self.reset()
        self.reference = np.asarray(reference, float)
        w = np.asarray(weights, float)
        if (self.reference.shape != (END-BEGIN, 4) or not np.isfinite(self.reference).all()
                or np.max(abs(self.reference)) > 30 or w.shape != BOUNDS.shape
                or not np.isfinite(w).all() or np.any(abs(w) > BOUNDS)):
            raise ValueError('Invalid pitch recovery parameters')
        self.weights = w.reshape(2, 6)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            for name in DEPENDENCIES:
                if str(z[name]) != sha256((Path(path).parent/name).read_bytes()).hexdigest():
                    raise ValueError('Incompatible pitch recovery parameters')
            return cls(z['reference'], z['weights'], z['onset'])

    def reset(self):
        self.enabled = False
        self.count = 0

    def adjust(self, k, cmd, q, dq, rate, rotation):
        if not BEGIN <= k < END:
            return cmd
        if k == BEGIN:
            self.reset()
            pitch = -rotation.as_matrix()[2, 0]
            if not np.isfinite(pitch):
                raise ValueError('Invalid pitch observation')
            self.enabled = bool(pitch < self.onset)
        if not self.enabled:
            return cmd
        sensed = observation(q, dq, rate, rotation)[0]
        error = self.reference[k-BEGIN] - sensed
        if not np.isfinite(error).all():
            raise ValueError('Invalid pitch recovery observation')
        # Positive when the projected forward inclination is below the reference.
        deficit = error[0] + .105*error[1]
        if deficit <= .023:
            return cmd
        active = min(1., (deficit-.023)/.115)
        fade = min(1., (k-BEGIN+1)/3., (END-k)/16.)
        features = np.empty(6)
        features[:2] = (float(k < 171), float(k >= 171))
        features[2:] = np.clip(error / SCALE, -2., 2.)
        hip, ankle = np.clip(fade * active * (self.weights @ features), -LIMIT, LIMIT)
        self.count += 1
        out = cmd.copy()
        out[0] += hip
        out[6] += hip
        out[4] += ankle
        out[10] += ankle
        return out


class PitchRecovery:
    def __init__(self, *, pitch, **kwargs):
        super().__init__(**kwargs)
        self.pitch = pitch

    def action(self, k, prev):
        cmd, target = super().action(k, prev)
        if self.delayed and self.n == 2:
            if k == 0:
                self.pitch.reset()
            cmd = self.pitch.adjust(k, cmd, self.q, self.dq, self.imu.gyro, self.imu.rotation)
        return cmd, target


class PitchDriver(PitchRecovery, LaunchDriver):
    pass


class CombinedDriver(PitchRecovery, SecondDriver):
    pass
