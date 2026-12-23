"""Use the wall returns during the second landing to stay on the fourth bypass."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .wall import estimate


def link_pose(cloud, q, imu):
    points = np.asarray(cloud, dtype=float)
    q = np.asarray(q, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not 250 <= len(points) <= 65536
            or q.shape != (29,) or not np.isfinite(q).all()):
        return None
    points = points[np.isfinite(points).all(1)]
    if len(points) < 250 or imu.as_matrix()[2, 2] < .96:
        return None
    rotation = Rotation.from_euler('z', np.pi) * imu
    pose = estimate(points, q, rotation, [12.12, 14.91])
    if pose is None or not np.isfinite(pose).all():
        return None
    x, y, yaw, error, east, south = pose
    if (not (11.62 < x < 12.68 and 14.40 < y < 15.46 and -102. < yaw < -62.)
            or error > .012 or east < 80 or south < 45):
        return None
    return pose[:3]


class LinkWalk:
    def __init__(self, path):
        path = Path(path)
        cfg = json.loads(path.read_text())
        program = (path.parent/'hybrid_fast.json').read_bytes()
        if cfg['program'] != sha256(program).hexdigest():
            raise ValueError('Different link program')
        self.default = json.loads(program)[8]
        self.coefficients = np.asarray(cfg['coefficients'], dtype=float)
        if (self.coefficients.shape != (4,) or not np.isfinite(self.coefficients).all()
                or np.any(self.coefficients < [.0, -2., -2., 11.85])
                or np.any(self.coefficients > [2., 2., 2., 12.25])):
            raise ValueError('Invalid link model')
        self.motion = cfg['motion']
        if (len(self.motion) != 4 or type(self.motion[0]) is not int
                or not 30 <= self.motion[0] <= 110 or not np.isfinite(self.motion).all()
                or not .40 <= self.motion[1] <= .60 or not .0 <= self.motion[2] <= .30
                or abs(self.motion[3]) > .15 or self.default[0] <= self.motion[0]):
            raise ValueError('Invalid link correction')

    def predict(self, pose, rotation):
        if pose is None or np.shape(pose) != (3,) or not np.isfinite(pose).all():
            return None
        x, y, yaw = pose
        if not (11.62 < x < 12.68 and 14.40 < y < 15.46 and -102. < yaw < -62.):
            return None
        up = rotation.as_matrix()[2]
        if not np.isfinite(up).all() or up[2] < .96:
            return None
        reach, roll, pitch, _ = self.coefficients
        return float(x + reach*np.sin(np.deg2rad(yaw+80.)) + roll*up[1] + pitch*(-up[0]-.085))

    def segments(self, pose, rotation):
        predicted = self.predict(pose, rotation)
        if predicted is None or predicted >= self.coefficients[3]:
            return [self.default]
        # Preserve braking, settling, and the original takeoff schedule.
        return [self.motion, [self.default[0]-self.motion[0], *self.default[1:]]]
