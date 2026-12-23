"""Public robot geometry, copied from the distributed Panda MJCF.

No MuJoCo model or world state is read at inference. Joint measurements alone
determine the end effector's transform in the robot base frame.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

ARM_NAMES = tuple(f"robot0_joint{i}" for i in range(1, 8))
HOME = np.array([0., -.161037389, 0., -2.44459747, 0., 2.22675220, np.pi / 4])
LINK_POS = np.array([[0, 0, .333], [0, 0, 0], [0, -.316, 0],
                     [.0825, 0, 0], [-.0825, .384, 0], [0, 0, 0], [.088, 0, 0]])
LINK_RX = (0., -np.pi / 2, np.pi / 2, np.pi / 2,
           -np.pi / 2, np.pi / 2, np.pi / 2)


def transform(pos=(0., 0., 0.), quat=(1., 0., 0., 0.)) -> np.ndarray:
    """Homogeneous transform; quaternions follow MuJoCo's w,x,y,z order."""
    result = np.eye(4)
    q = np.asarray(quat, dtype=float)
    result[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    result[:3, 3] = pos
    return result


def forward(joints) -> np.ndarray:
    q = np.asarray(joints, dtype=float)
    if q.shape != (7,) or not np.all(np.isfinite(q)):
        raise ValueError("Panda forward kinematics requires 7 finite joint positions")
    result = np.eye(4)
    for pos, rx, angle in zip(LINK_POS, LINK_RX, q):
        local = np.eye(4)
        local[:3, 3] = pos
        local[:3, :3] = (Rotation.from_rotvec([rx, 0, 0]) *
                          Rotation.from_rotvec([0, 0, angle])).as_matrix()
        result = result @ local
    result = result @ transform((0, 0, .1065), (.924, 0, 0, -.383))
    result = result @ transform(quat=(.707107, 0, 0, -.707107))
    return result @ transform((0, 0, .097))


def pose_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.r_[target[:3, 3] - current[:3, 3],
                 Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).as_rotvec()]


def grasp_rotation(axis_xy) -> np.ndarray:
    direction = np.asarray([*axis_xy, 0.], float)
    direction /= np.linalg.norm(direction)
    # The distributed gripper closes along its local X axis. Local Y follows
    # the pencil so that pitching about local X raises the pencil upright.
    z = np.array([0., 0., -1.])
    return np.column_stack((np.cross(direction, z), direction, z))
