"""Use leveled LiDAR wall returns at rest to select a bounded exit gait."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .wall import estimate


def in_exit_area(x, y, heading):
    return 11.2 < x < 12.7 and 10.64 < y < 11.8 and -104. < heading < -58.


def exit_pose(cloud, q, imu):
    cloud = np.asarray(cloud, dtype=float)
    q = np.asarray(q, dtype=float)
    if (cloud.ndim != 2 or cloud.shape[1] != 3 or not 250 <= len(cloud) <= 65536
            or q.shape != (29,) or not np.isfinite(q).all()):
        return None
    cloud = cloud[np.isfinite(cloud).all(1)]
    if len(cloud) < 250 or imu.as_matrix()[2, 2] < .96:
        return None
    # The IMU heading origin is the west-facing entrance pose.
    rot = Rotation.from_euler('z', np.pi) * imu
    pose = estimate(cloud, q, rot, [11.86, 11.16])
    if pose is None or not np.isfinite(pose).all():
        return None
    x, y, heading, error, east, south = pose
    if (not in_exit_area(x, y, heading)
            or error > .012 or east < 45 or south < 80):
        return None
    return pose[:3]


class ExitGait:
    def __init__(self, path):
        path = Path(path)
        cfg = json.loads(path.read_text())
        program = (path.parent/'hybrid_fast.json').read_bytes()
        if cfg['program'] != sha256(program).hexdigest():
            raise ValueError('Wrong exit program')
        self.default = json.loads(program)[-3:]
        self.near, self.far, self.yaw_gain = cfg['cuts']
        if not (10.9 <= self.near <= 11.3 and 11.4 <= self.far <= 12.1 and 0 <= self.yaw_gain <= .04):
            raise ValueError('Invalid exit thresholds')
        self.actions = [self.default, cfg['near'], cfg['far']]
        for route in self.actions:
            if len(route) != 3 or route[-1] != self.default[-1]:
                raise ValueError('Invalid exit stop')
            for k, part in enumerate(route[:2]):
                if (len(part) != 4 or type(part[0]) is not int or not 80 <= part[0] <= 108
                        or not np.isfinite(part).all() or np.any(np.abs(part[1:]) > [.60, .40, .70])
                        or not (0. < part[1] and (k != 0 or part[2] > 0.))):
                    raise ValueError('Invalid exit motion')

    def index(self, pose):
        if pose is None or np.shape(pose) != (3,) or not np.isfinite(pose).all():
            return 0
        x, y, yaw = pose
        if not in_exit_area(x, y, yaw):
            return 0
        if y < self.near:
            return 1
        if x + self.yaw_gain*(yaw+80.) < self.far:
            return 2
        return 0

    def route(self, pose):
        return self.actions[self.index(pose)]
