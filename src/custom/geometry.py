"""Public, non-random arena geometry. Never load the organiser's scenario/objects.

Coordinates come from the published arena/door/cliff coordinate tables. Room
semantics, cone colours and movable object coordinates are deliberately absent.
"""
from __future__ import annotations

import math
import numpy as np

ROOM_OPENINGS = ((2.8585, 4.3274), (9.7, 11.3), (16.7, 18.3))
DOOR_CENTRES = tuple((a+b)/2. for a, b in ROOM_OPENINGS)
NORTH_OPENING = (14.8, 16.2)
WEST_OPENING = (8.35, 9.85)


def near_door(xy):
    """Bound any clearance exception to the five ordinary floor openings."""
    x, y = xy
    return ((abs(x-18.) <= .55 and min(abs(y-c) for c in DOOR_CENTRES) <= .95)
            or (abs(y-21.) <= .55 and NORTH_OPENING[0]-.15 <= x <= NORTH_OPENING[1]+.15)
            or (abs(x-13.) <= .55 and WEST_OPENING[0]-.15 <= y <= WEST_OPENING[1]+.15))

PITS = ((6.65, 13., 19.25, 19.60), (5.5, 11.85, 17.60, 18.10),
        (6.65, 13., 15.80, 16.45), (5.5, 11.85, 13.90, 14.65),
        (6.65, 13., 11.90, 12.75))


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def rotation2(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array(((c, -s), (s, c)))


def transform2(points, pose):
    return np.asarray(points) @ rotation2(float(pose[2])).T + np.asarray(pose[:2])


def _split(axis, constant, lo, hi, openings):
    intervals = []
    cursor = lo
    for a, b in sorted(openings):
        if a > cursor:
            intervals.append((cursor, a))
        cursor = b
    if cursor < hi:
        intervals.append((cursor, hi))
    return [((constant, a), (constant, b)) if axis == 'x'
            else ((a, constant), (b, constant)) for a, b in intervals]


def wall_segments():
    walls = [((5.5, 0.), (23., 0.)), ((5.5, 0.), (5.5, 21.)),
             ((23., 0.), (23., 21.)), ((5.5, 10.5), (13., 10.5)),
             ((5.5, 21.), (13., 21.)), ((18., 21.), (23., 21.)),
             ((13., 21.), (13., 26.)), ((18., 21.), (18., 26.)),
             ((13., 26.), (18., 26.)), ((18., 7.), (23., 7.)),
             ((18., 14.), (23., 14.))]
    walls += _split('x', 13., 0., 21., [WEST_OPENING, (10.775, 11.975), (19.525, 20.725)])
    walls += _split('x', 18., 0., 21., ROOM_OPENINGS)
    walls += _split('y', 21., 13., 18., [NORTH_OPENING])
    return np.asarray(walls, dtype=float)


WALLS = wall_segments()


def nearest_segments(points, segments=WALLS):
    """Return closest points on line segments and their distances (N x M)."""
    points = np.asarray(points, dtype=float)
    a, b = segments[:, 0], segments[:, 1]
    d = b - a
    t = np.clip(np.sum((points[:, None, :] - a) * d, axis=2) /
                np.maximum(np.sum(d*d, axis=1), 1e-12), 0., 1.)
    closest = a + t[..., None] * d
    distances = np.linalg.norm(points[:, None, :] - closest, axis=2)
    ids = distances.argmin(axis=1)
    return closest[np.arange(len(points)), ids], distances[np.arange(len(points)), ids]


def cloud_xyz(message):
    """Respect PointCloud2 offsets, padding, row stride, and endianness."""
    fields = {f.name: f for f in message.fields}
    if any(name not in fields or fields[name].datatype != 7 for name in ('x', 'y', 'z')):
        raise ValueError('PointCloud2 requires FLOAT32 x, y, z fields')
    dtype = np.dtype({'names': ['x', 'y', 'z'],
                      'formats': [('>' if message.is_bigendian else '<')+'f4']*3,
                      'offsets': [fields[n].offset for n in ('x', 'y', 'z')],
                      'itemsize': message.point_step})
    data = np.ndarray((message.height, message.width), dtype=dtype,
                      buffer=message.data, strides=(message.row_step, message.point_step))
    xyz = np.stack([data[n].ravel() for n in ('x', 'y', 'z')], axis=1).astype(float)
    return xyz[np.isfinite(xyz).all(axis=1)]


def mapped_cloud(buffer, message):
    """Use the team's LiDAR/IMU map transform at the scan's own timestamp."""
    from rclpy.time import Time
    from scipy.spatial.transform import Rotation
    from tf2_ros import TransformException

    try:
        tf = buffer.lookup_transform(
            'map', message.header.frame_id, Time.from_msg(message.header.stamp)).transform
        r, t = tf.rotation, tf.translation
        R = Rotation.from_quat([r.x, r.y, r.z, r.w]).as_matrix()
        return cloud_xyz(message) @ R.T + [t.x, t.y, t.z]
    except (TransformException, ValueError, BufferError, TypeError, KeyError):
        return None
