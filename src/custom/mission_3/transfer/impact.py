"""Short leg correction selected from pre-landing IMU and encoder history."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from .gravity import GravityDriver
from .sensor_balance import observation

SAMPLE_FRAMES = (130, 135, 140)
MAX_SHIFT = np.tile([.105, .085, .060, .11, .11, .075], 2)
DURATION = 25


class ImpactCorrection:
    def __init__(self, path):
        path = Path(path)
        manifest = path.parent / 'model/manifest.json'
        with np.load(path, allow_pickle=False) as data:
            if str(data['model']) != sha256(manifest.read_bytes()).hexdigest():
                raise ValueError('Impact correction does not match the jump policy')
            if tuple(data['frames']) != SAMPLE_FRAMES:
                raise ValueError('Unexpected sensor frames')
            self.center = data['center']
            self.scale = data['scale']
            self.basis = data['basis']
            self.weights = data['weights']
            self.shifts = data['shifts']
            self.width = float(data['width'])
            self.threshold = float(data['threshold'])
        if (self.center.shape != (24,) or self.scale.shape != (24,)
                or self.basis.ndim != 2 or self.basis.shape[1] != 24
                or not 1 <= len(self.basis) <= 512
                or self.weights.shape != (len(self.basis), 3) or self.shifts.shape != (3, 12)
                or not all(np.isfinite(x).all() for x in (
                    self.center, self.scale, self.basis, self.weights, self.shifts))
                or not .1 <= self.width <= 2. or not 0. < self.threshold < 1.
                or (self.scale < .01).any() or (np.abs(self.shifts) > MAX_SHIFT).any()):
            raise ValueError('Invalid impact correction data')
        self.reset()

    def reset(self):
        self.history = []
        self.selected = None
        self.score = None

    def adjust(self, frame, command, q, dq, gyro, rotation):
        if frame in SAMPLE_FRAMES:
            if len(self.history) != SAMPLE_FRAMES.index(frame):
                raise ValueError('Incomplete pre-landing sensor history')
            reading = observation(q, dq, gyro, rotation).ravel()
            if not np.isfinite(reading).all():
                raise ValueError('Invalid pre-landing sensor input')
            self.history.append(reading)
            if frame == SAMPLE_FRAMES[-1]:
                features = (np.concatenate(self.history) - self.center) / self.scale
                distance = np.square(self.basis - features).mean(axis=1)
                scores = np.exp(-distance / (2*self.width**2)) @ self.weights
                self.score = float(scores.max())
                if self.score > self.threshold:
                    self.selected = int(scores.argmax())

        elapsed = frame - SAMPLE_FRAMES[-1]
        if self.selected is None or not 0 <= elapsed < DURATION:
            return command
        blend = min(1., (elapsed+1)/4., (DURATION-elapsed)/13.)
        adjusted = command.copy()
        adjusted[:12] += blend * self.shifts[self.selected]
        return adjusted


class ImpactDriver(GravityDriver):
    def __init__(self, *, correction, **kwargs):
        super().__init__(**kwargs)
        self.correction = correction

    def action(self, k, prev):
        command, history = super().action(k, prev)
        if k == 0:
            self.correction.reset()
        if self.n in (2, 3):
            command = self.correction.adjust(k, command, self.q, self.dq,
                                             self.imu.gyro, self.imu.rotation)
        return command, history
