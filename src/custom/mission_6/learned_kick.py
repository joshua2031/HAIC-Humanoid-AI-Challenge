"""Team kick actor. Both training and ROS use the same observation and action mapping."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from custom.mission_6 import kick


DT = .02
RECOVER = .35
WALK_BACK = -.12
WALK_SECONDS = 1.6
OBS = 2 * len(kick.NAMES) + 10
WIDTH = 64
ACT = len(kick.NAMES)
LIMIT = np.array([.24, .14, .16, .28, .20, .13] * 2 + [.15, .16])
FORMAT = 1


@dataclass(frozen=True)
class Setup:
    standoff_m: float = kick.STANDOFF
    lateral_offset_m: float = 0.
    yaw_compensation_deg: float = 0.
    phase_speed: float = 1.

    @property
    def duration(self):
        return kick.DURATION / self.phase_speed + RECOVER

    def lateral(self, foot):
        return kick.lateral(foot) + (1 if foot == 'left' else -1) * self.lateral_offset_m

    def yaw(self, heading, foot):
        return heading + np.deg2rad((1 if foot == 'left' else -1) * self.yaw_compensation_deg)


def observation(elapsed, foot, power, q, dq, gyro, accel, setup):
    phase = np.pi * np.clip(elapsed / setup.duration, 0., 1.)
    return np.clip(np.r_[np.asarray(q) - kick.REST, np.asarray(dq) * .16,
                         np.asarray(gyro) * .32, np.asarray(accel) / 16.,
                         np.sin(phase), np.cos(phase), 1. if foot == 'left' else -1.,
                         power], -4., 4.).astype(np.float32)


def target(raw_action, elapsed, foot, power, setup):
    ref = kick.pose(elapsed * setup.phase_speed, foot, power)
    # Fade in and out so the first and last joint commands meet the reference.
    envelope = np.clip(min(elapsed, setup.duration - elapsed) / .10, 0., 1.)
    return ref + envelope * LIMIT * np.tanh(raw_action)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Actor:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            if int(archive['format']) != FORMAT or str(archive['reference']) != digest(kick.__file__):
                raise ValueError('The motion checkpoint is incompatible with this kick reference.')
            self.setup = Setup(*map(float, archive['setup']))
            self.layers = [(archive[f'w{i}'], archive[f'b{i}']) for i in range(3)]
        for (w, b), n, m in zip(self.layers, (OBS, WIDTH, WIDTH), (WIDTH, WIDTH, ACT)):
            if w.shape != (m, n) or b.shape != (m,) or not (np.isfinite(w).all() and np.isfinite(b).all()):
                raise ValueError('Invalid motion checkpoint layers.')
        if not .7 <= self.setup.phase_speed <= 1.4:
            raise ValueError('Invalid kick phase speed.')

    def action(self, obs):
        for weight, bias in self.layers[:-1]:
            obs = np.tanh(weight @ obs + bias)
        weight, bias = self.layers[-1]
        return weight @ obs + bias
