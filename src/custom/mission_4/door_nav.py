"""Room survey boundary and fallback to the shared walking controller."""
import time

from custom.walking import DoorExit, can_back_out, follow_path, obstructed, segment_clear


def follow(robot, goal, yaw, timeout, tolerance, doors):
    """Return None when the general navigator should use the remaining budget."""
    return follow_path(robot, goal, yaw, timeout, tolerance, time, DoorExit(doors))
