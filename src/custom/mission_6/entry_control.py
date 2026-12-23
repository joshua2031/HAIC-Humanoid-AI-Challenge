"""Stop prediction from ROS demonstrations and goalkeeper-aware approach timing."""
import numpy as np

from custom.mission_6 import contact, drive
from custom.mission_6.field_vision import keeper_fit


def brake_features(speed, age, sample, attitude):
    """Only quantities available before publishing a stop command."""
    q, dq, gyro, _ = sample
    left = contact.toe_position(q, 'left', attitude)
    right = contact.toe_position(q, 'right', attitude)
    return np.array([speed[0], speed[1], np.clip(age, 0., .3),
                     left[0] - right[0], left[2] - right[2],
                     .5 * (left[0] + right[0]), dq[0] - dq[6], dq[3] - dq[9],
                     attitude[0], attitude[1], gyro[0], gyro[1], gyro[2]], float)


class BrakeModel:
    def __init__(self, filename):
        with np.load(filename, allow_pickle=False) as weights:
            for key, shape in (('mean', (13,)), ('scale', (13,)), ('w', (14, 3))):
                value = weights[key]
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError('Invalid brake model')
                setattr(self, key, value)
        if np.any(self.scale <= 0.):
            raise ValueError('Invalid brake feature scale')

    def predict(self, speed, age, sample, attitude):
        if not -.035 <= age <= .38:
            return None
        x = brake_features(speed, age, sample, attitude)
        if not np.isfinite(x).all():
            return None
        value = np.r_[1., np.clip((x-self.mean)/self.scale, -3., 3.)] @ self.w
        return np.clip(value, [.012, -.050, -.066], [.108, .050, .066])


class KeeperModel:
    def __init__(self, filename):
        with np.load(filename, allow_pickle=False) as model:
            self.prior, self.gain, self.uncertainty = (
                float(model[k]) for k in ('prior', 'gain', 'uncertainty'))
        if not (1.15 < self.prior < 2.48 and 0. <= self.gain <= 1.
                and .0 < self.uncertainty < .5):
            raise ValueError('Invalid goalkeeper calibration')

    def fit(self, observations, now):
        # Never generate a phase from a clock or a prior alone.
        result = keeper_fit(observations, now)
        if result is None:
            return None
        amplitude = np.linalg.norm(result)
        if abs(amplitude - self.prior) < .26:
            result *= 1. + self.gain * (self.prior/amplitude - 1.)
        return result


class TimedPolicy(drive.Policy):
    """Control arrival during the approach. Re-evaluate using the settled yaw."""
    def delay(self, fit, ball, goal, now, remaining):
        if fit is None or remaining <= .23:
            return None
        slots = np.arange(.14, min(3.14, remaining-.08), .025)
        gaps = self.clearance(fit, ball, goal, now+slots)
        # Preserve more clearance on long shots, where small heading errors
        # amplify across the keeper lane. Prefer the earlier of comparable slots.
        reserve = 1.45 if ball[1] > 7. else 1.18
        i = int(np.argmax(np.minimum(gaps, reserve) - .085*slots))
        return float(slots[i]) if np.isfinite(gaps[i]) and gaps[i] >= 0. else None


def plan_pace(policy, fit, xy, goal, now, distance, reserve):
    """Schedule the long part of the walk. The last 26 cm are always slow."""
    if fit is None or distance < .42:
        return .30, None
    speeds = np.linspace(.245, .335, 19)
    # Slow segment, foot settling, and a fresh support check are included in ETA.
    # Include walking acceleration and the measured delay between stop, the
    # support check and the first permitted launch in the ROS pilot.
    eta = (distance - .26) / speeds + .20/.155 + .97
    crossing = policy.clearance(fit, xy, goal, now+eta)
    score = np.minimum(crossing - reserve, .78) - .19*(eta-eta.min())
    i = int(np.argmax(score))
    if not np.isfinite(score[i]) or crossing[i] < reserve:
        return .32, None
    return float(speeds[i]), float(now + eta[i])


def update_pace(cruise, target, now, remaining):
    """Use measured progress, without speeding up during the braking segment."""
    if target is None or remaining <= .45:
        return cruise
    left = target - now - .20/.155 - .76
    if left <= 0.:
        return .335
    return float(np.clip((remaining - .26) / left, .245, .335))


def phase_features(speed, age, sample, attitude):
    """Both foot positions, phase of the leg swing and measured motion."""
    x = brake_features(speed, age, sample, attitude)
    q, dq, _, _ = sample
    left = contact.toe_position(q, 'left', attitude)
    right = contact.toe_position(q, 'right', attitude)
    return np.r_[x, left[1]-right[1], left[1]+right[1], q[1]-q[7],
                 dq[1]-dq[7], dq[0]+dq[6], dq[3]+dq[9],
                 abs(x[3]), abs(x[4]), x[3]*x[4]]


class SupportModel:
    """Check whether stopping now is likely to yield a stable kicking base."""
    def __init__(self, filename):
        with np.load(filename, allow_pickle=False) as weights:
            self.mean, self.scale, self.w = (weights[k] for k in ('mean','scale','w'))
            self.lead = float(weights['lead'])
            self.height = float(weights['height'])
        if (not .025 <= self.lead <= .10 or not -.02 <= self.height <= .015
                or self.mean.shape != (22,) or self.scale.shape != (22,)
                or self.w.shape != (23, 5) or np.any(self.scale <= 0.)
                or not np.isfinite(np.r_[self.mean,self.scale,self.w.ravel()]).all()):
            raise ValueError('Invalid support model')

    def predict(self, speed, age, sample, attitude):
        if not -.035 <= age <= .38:
            return None
        x = phase_features(speed, age, sample, attitude)
        if not np.isfinite(x).all():
            return None
        result = np.r_[1., np.clip((x-self.mean)/self.scale, -3., 3.)] @ self.w
        preferred = x[3] >= self.lead and x[4] <= self.height
        return np.r_[np.clip(result, [.012,-.050,-.066,-.115,.16],
                             [.108,.050,.066,.115,.28]), float(preferred)]


def should_stop(distance, predicted, phase):
    """Prefer a stable step inside a small window around the stop prediction."""
    dx, _, _ = predicted
    forward, _, _, stride, width, lead = phase
    preferred = lead and abs(stride) < .065 and width >= .195
    # Never wait for the next step past this limit, even with a poor base.
    threshold = .55*dx + .45*forward + (.022 if preferred else -.010)
    return distance <= max(.038, dx-.012, threshold)
