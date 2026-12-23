"""G1 leg forward kinematics and sensor gates for the M6 kick."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from custom.mission_6 import kick


# Public G1 leg chain (g1_sensors.urdf), in kick.LEGS order. The two
# front collision spheres are centred at (0.12, ±0.03, -0.03) in the sole.
_ORIGINS = np.array([[0., .064452, -.1027], [0., .052, -.030465],
                     [.025001, 0., -.12412], [-.078273, .0021489, -.17734],
                     [0., -.000094445, -.30001], [0., 0., -.017558]])
_FIXED = Rotation.from_euler('y', [0., -.1749, 0., .1749, 0., 0.]).as_matrix()
_AXES = np.eye(3)[[1, 0, 2, 1, 1, 0]]


def toe_position(q, foot, attitude):
    """Toe midpoint relative to pelvis, in a level frame with pelvis yaw."""
    index = {'left': 0, 'right': 6}[foot]
    origins = _ORIGINS * [1., 1. if index == 0 else -1., 1.]
    joints = Rotation.from_rotvec(_AXES * np.asarray(q[index:index+6])[:, None]).as_matrix()
    rotation = Rotation.from_euler('xy', attitude).as_matrix()
    xyz = np.zeros(3)
    for offset, fixed, joint in zip(origins, _FIXED, joints):
        xyz += rotation @ offset
        rotation = rotation @ fixed @ joint
    return xyz + rotation @ [.12, 0., -.03]


_REFERENCE = {foot: toe_position(kick.REST, foot, (0., 0.)) for foot in ('left', 'right')}


def attitude(m, sample):
    data = getattr(m, '_localization', None)
    if isinstance(data, dict) and 'attitude_rp' in data:
        return np.asarray(data['attitude_rp'], float)
    # Only used by stationary callers when the estimator has no roll/pitch.
    x, y, z = sample[3]
    return np.array([math.atan2(y, z), math.atan2(-x, math.hypot(y, z))])


def toe_shift(q, foot, rp):
    # Keep the checkpoint's nominal ball-to-toe distance. Only the difference
    # from the neutral configuration is a correction to the pelvis setpoint.
    return toe_position(q, foot, rp) - _REFERENCE[foot]


def alignment_offset(q, foot, rp):
    # The actor returns towards REST before impact. A pitch error common to
    # both legs moves both projected toes together by many centimetres. Use
    # the difference between the feet and limit the shared correction.
    other = 'right' if foot == 'left' else 'left'
    a = toe_shift(q, foot, rp)[:2]
    b = toe_shift(q, other, rp)[:2]
    common = (a+b)/2.
    shift = .5*(a-common) + np.clip(.25*common, -.006, .006)
    return np.clip(shift, -.014, .014)


def launch_base(q, rp):
    """A narrow or staggered stance leaves less room for the weight shift."""
    left, right = (toe_position(q, foot, rp) for foot in ('left', 'right'))
    stride, width = left[:2]-right[:2]
    nominal = _REFERENCE['left'][1]-_REFERENCE['right'][1]
    return bool(abs(stride) <= .07 and width >= nominal-.030), float(stride), float(width)


def supported(sample, rp, *, recovering=False):
    """Check the estimated sole heights and the tilt in the direction of travel."""
    if np.shape(rp) != (2,) or not np.isfinite(rp).all():
        return False
    if recovering:
        # The recovery step catches a backwards lean. Lateral and forward
        # tilts cannot be caught by that step.
        if abs(rp[0]) > .17 or not -.395 <= rp[1] <= .14:
            return False
    elif np.linalg.norm(rp) > .19:
        return False
    left, right = (toe_position(sample[0], foot, rp) for foot in ('left', 'right'))
    return abs(left[2]-right[2]) <= .040
