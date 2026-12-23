"""Localize from wall planes and infer cliff edges from measured floor returns.

Only the published room dimensions, landing length and *set* of possible
widths are fixed. The course order is unknown to the controller.
"""

from collections import deque
from itertools import permutations

import numpy as np
from scipy.spatial.transform import Rotation

# Inner faces of the four 8 cm walls, in the public map frame.
WEST, EAST = 5.54, 12.96
SOUTH, NORTH = 10.54, 20.96
FLOOR_SOUTH, FLOOR_NORTH = 10.75, 20.75
LANDING = 1.15
WIDTHS = (0.35, 0.50, 0.65, 0.75, 0.85)
JUMPS = (0, 2, 4)
ORDERS = np.array(list(permutations(WIDTHS)))
PREVIOUS = np.column_stack((np.zeros(len(ORDERS)), np.cumsum(ORDERS[:, :-1], axis=1)))
NEAR = np.round(FLOOR_NORTH - LANDING * np.arange(1, 6) - PREVIOUS, 2)
FAR = NEAR - ORDERS
# A return in the centre of an opening contradicts that hypothesis. Ignore
# points within half a histogram bin plus a few mm of a vertical edge.
CM = np.arange(round(FLOOR_SOUTH * 100), round(FLOOR_NORTH * 100) + 1)
Y = CM[:, None, None] * 0.01
IN_GAP = np.any((Y > FAR + 0.009) & (Y < NEAR - 0.009), axis=2).T.astype(np.int32)


def relative_points(cloud, q, rotation):
    """Apply the G1 LiDAR mount and the encoder-measured three waist angles."""
    waist = rotation * Rotation.from_euler("ZXY", q[12:15])
    base = rotation * Rotation.from_euler("z", q[12])
    offset = base.apply([-0.0039635, 0.0, 0.044])
    return waist.apply(cloud + [0.0054, 0.0, 0.52258]) + offset


def fit(cloud, q, rot, expected, sample=5):
    """Fit two independent wall directions, starting from the previous scan.

    Solve a point-to-plane least squares problem for horizontal translation
    and small roll, pitch and yaw corrections. A single wall cannot constrain
    the pose. Reject a degenerate system instead of moving on an extrapolation.
    """
    x, y = expected[:2]
    points = relative_points(cloud[::sample], q, rot)
    points = points[(points[:, 2] > 0.06) & (points[:, 2] < 1.62)]
    if len(points) < 100:
        return None
    delta = Rotation.identity()
    for limit in (0.58, 0.29, 0.125, 0.060, 0.025, 0.013):
        rx, ry, rz = delta.apply(points).T
        wx, wy = x + rx, y + ry
        ex = np.where(wx < (WEST + EAST) / 2, WEST, EAST) - wx
        ey = np.where(wy < (SOUTH + NORTH) / 2, SOUTH, NORTH) - wy
        ix = np.flatnonzero((abs(ex) < limit) & (wy > SOUTH - 0.28) & (wy < NORTH + 0.28))
        iy = np.flatnonzero((abs(ey) < limit) & (wx > WEST - 0.28) & (wx < EAST + 0.28))
        count = len(ix)
        if min(count, len(iy)) < 20:
            return None
        jac = np.zeros((count + len(iy), 5))
        jac[:count, 0] = 1.0
        jac[:count, 3] = rz[ix]
        jac[:count, 4] = -ry[ix]
        jac[count:, 1] = 1.0
        jac[count:, 2] = -rz[iy]
        jac[count:, 4] = rx[iy]
        errors = np.concatenate((ex[ix], ey[iy]))
        try:
            update = np.linalg.solve(jac.T @ jac, jac.T @ errors)
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(update).all():
            return None
        x += update[0]
        y += update[1]
        delta = Rotation.from_rotvec(update[2:]) * delta
    level = delta * rot
    quality = (np.median(abs(errors)), len(ix), len(iy), delta.magnitude())
    return np.array([x, y, level.as_euler("xyz")[2]]), level, quality


def floor(cloud, q, pose, rotation):
    """Only sample the central strip, where neither side has a bypass."""
    points = relative_points(cloud, q, rotation) + [pose[0], pose[1], 0.78]
    x, y, z = points.T
    return points[(abs(z) < 0.09) & (x > 6.86) & (x < 11.62) & (y > 10.7) & (y < 20.8)]


def score_bands(ys):
    ys = np.asarray(ys)
    ys = ys[np.isfinite(ys) & (ys >= FLOOR_SOUTH) & (ys <= FLOOR_NORTH)]
    if len(ys) < 110:
        return None
    counts = np.bincount(np.rint(ys * 100).astype(int) - CM[0], minlength=len(CM))
    # Limit the influence of one rim hit by many LiDAR beams.
    loss = IN_GAP @ np.minimum(6, counts).astype(np.int32)
    if loss.min() > 0.03 * len(ys):
        return None
    return loss


class Layout:
    """Lock the three relevant edges once all likely orders agree on them."""

    def __init__(self):
        self.scans = deque(maxlen=12)
        self.lips = None

    def add(self, y):
        if self.lips is not None:
            return self.lips
        loss = score_bands(y)
        if loss is None:
            return None
        self.scans.append(loss)
        if len(self.scans) >= 3:
            total = np.sum(self.scans, axis=0)
            candidates = NEAR[total <= total.min() + 2][:, JUMPS]
            if np.max(np.ptp(candidates, axis=0)) < 0.01:
                self.lips = candidates[0].copy()
        return self.lips
