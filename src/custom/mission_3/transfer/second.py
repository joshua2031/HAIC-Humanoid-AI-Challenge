"""Second jump residual from LiDAR landing geometry, entry stance and live tracking errors."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from .launch import LaunchDriver
from .sensor_balance import observation

BEGIN, END = 110, 158
LIMIT = .065
# Gap between the two clusters observed in stopped ROS encoder samples.
STANCE_THRESHOLD = .04
BOUNDS = np.array([.14, .30, .30, .10, .10, .10, .10, .10, .10, .10, .06, .06])


class SecondCorrection:
    def __init__(self, reference, weights, narrow_weights):
        self.reference = np.asarray(reference, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        self.narrow_weights = np.asarray(narrow_weights, dtype=float)
        if (self.narrow_weights.shape != BOUNDS.shape or not np.isfinite(self.narrow_weights).all()
                or np.any(abs(self.narrow_weights) > BOUNDS)):
            raise ValueError('Invalid stance feedback')
        if (self.reference.shape != (END-BEGIN, 4) or not np.isfinite(self.reference).all()
                or np.max(abs(self.reference)) > 80 or self.weights.shape != BOUNDS.shape
                or not np.isfinite(self.weights).all() or np.any(abs(self.weights) > BOUNDS)):
            raise ValueError('Invalid second-jump feedback')
        self.reset()

    @classmethod
    def load(cls, path):
        base = Path(path).parent
        with np.load(path, allow_pickle=False) as z:
            for key, name in [('model','model/manifest.json'), ('first','launch.npz'),
                              ('approach','approach.json'), ('balance','sensor_balance.npz'),
                              ('handoff','handoff.npz')]:
                if str(z[key]) != sha256((base/name).read_bytes()).hexdigest():
                    raise ValueError('Incompatible second-jump model')
            return cls(z['reference'], z['weights'], z['narrow_weights'])

    def reset(self):
        self.distance = None
        self.context = None
        self.narrow = False

    def approach(self, pose, elapsed, command, coefficients):
        # Use the accepted scan only. Estimate displacement under the chosen
        # approach command with the same gait calibration as Approach.decide.
        self.reset()
        if pose is None or not 1.18 <= elapsed <= 1.42 or not np.isfinite(pose).all():
            return
        _, y, yaw, edge = pose
        if not (14.96 < edge < 15.9 and -95. < yaw < -66.):
            return
        vx = command[1]
        fwd, left, _ = (coefficients[0] + (1.40-elapsed)*np.array([.5808,-.19,-.0982])
                        + (command[0]-64)*coefficients[1]
                        + (vx-.5808)*coefficients[2])
        angle = np.deg2rad(yaw)
        distance = y + np.sin(angle)*fwd + np.cos(angle)*left - edge
        if .80 <= distance <= 1.90:
            self.distance = float(distance)

    def enter(self, q, rotation):
        self.context = None
        self.narrow = False
        if self.distance is None:
            return
        up = rotation.as_matrix()[2]
        asymmetry = q[0]-q[6] + .5*(q[3]-q[9])
        state = np.array([(self.distance-1.28)/.30, (asymmetry-.045)/.04, up[1]/.012])
        if not np.isfinite(state).all():
            raise ValueError('Invalid second-jump stance')
        self.narrow = bool(asymmetry < STANCE_THRESHOLD)
        self.context = np.clip(state, -1.5, 1.5).tolist()

    def adjust(self, k, command, target, previous, q, dq, gyro, rotation):
        if self.context is None or not BEGIN <= k < END:
            return command
        if previous is None:
            raise ValueError('Missing second-jump history')
        z = observation(q, dq, gyro, rotation)[0]
        error = (z - self.reference[k-BEGIN]) / [.060, .8, .055, 1.5]
        if not np.isfinite(error).all():
            raise ValueError('Invalid second-jump observation')
        error = np.clip(error, -2., 2.)
        w = self.narrow_weights if self.narrow else self.weights
        gain = w[0] if k < 117 else w[1 if k < 135 else 2]
        gain += w[3:6] @ self.context + w[6:10] @ error
        delta = np.clip(gain, -.08, .30) * (target - previous)
        if k >= 130:
            pitch = np.clip(error[0] + .5*error[1], -1., 1.)
            hip, ankle = min(1., (k-130)/6.) * pitch * w[10:]
            delta[[0, 6]] += hip
            delta[[4, 10]] += ankle
        fade = min(1., (k-BEGIN+1)/4., (END-k)/12.)
        return command + np.clip(fade*delta, -LIMIT, LIMIT)


class SecondDriver(LaunchDriver):
    def __init__(self, *, second, **kwargs):
        super().__init__(**kwargs)
        self.second = second

    def action(self, k, prev):
        command, target = super().action(k, prev)
        if self.delayed and self.n == 2:
            if k == 0:
                self.second.enter(self.q, self.imu.rotation)
            command = self.second.adjust(k, command, target, prev, self.q, self.dq,
                                         self.imu.gyro, self.imu.rotation)
        return command, target
