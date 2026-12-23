"""Task-level waypoints from camera measurements; Cartesian actions are learned."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .kinematics import grasp_rotation

GRASP_OFFSET = .11
PENCIL_HALF_LENGTH = .1445


@dataclass
class Stage:
    name: str
    pose: np.ndarray
    closed: bool
    hold: float


def stages(pencil, holder_rim, axis_xy):
    pencil, holder = np.asarray(pencil), np.asarray(holder_rim)
    axis = np.asarray(axis_xy, float)
    axis /= np.linalg.norm(axis)
    if axis @ pencil[:2] > 0:
        axis = -axis
    # Grasp close to the end toward the robot. With this contact model a
    # centre pinch cannot transmit the wrist's 90-degree twist reliably. An
    # end grasp lets gravity swing the pencil vertical while keeping the
    # upper segment short and retaining margin before the rounded end cap.
    pick = pencil + np.r_[axis * GRASP_OFFSET, 0.]
    grasp = grasp_rotation(axis)
    insertion_offset = PENCIL_HALF_LENGTH + GRASP_OFFSET - .03
    plan = [
        ("approach", pick + [0, 0, .17], grasp, False, 0.),
        # Grip-site origin is 3.6mm below the contact pads in a top-down
        # grasp. Put the pad centres at the measured pencil centre height.
        ("grasp height", pick + [0, 0, -.004], grasp, False, .25),
        ("close", pick + [0, 0, -.004], grasp, True, 1.),
        ("lift", pick + [0, 0, .45], grasp, True, 2.5),
        ("align above opening", holder + [0, 0, .32], grasp, True, 1.),
        ("insert", holder + [0, 0, insertion_offset], grasp, True, .8),
        ("release", holder + [0, 0, insertion_offset], grasp, False, 1.3),
        ("retract", holder + [0, 0, .35], grasp, False, .5),
    ]
    result = []
    for name, xyz, rotation, closed, hold in plan:
        pose = np.eye(4)
        pose[:3, 3], pose[:3, :3] = xyz, rotation
        result.append(Stage(name, pose, closed, hold))
    return result
