"""Public doorway geometry shared by the offline route estimator and live camera control."""
import math

Y = (17.5, 10.5, 3.59)
SLOTS = ("north", "middle", "south")


def visible(pose, slot):
    if pose is None or not all(map(math.isfinite, pose)):
        return False
    x, y, yaw = pose
    error = math.atan2(Y[slot]-y, 18.0-x)-yaw
    return (13.42 <= x <= 16.88 and abs(y-Y[slot]) <= 1.29
            and abs(yaw) <= .59 and abs(error) <= (.29 if x < 15 else .245))


def waypoint(pose, slot, last):
    """Do not move if a trained sight line is already available."""
    if visible(pose, slot):
        return None
    cy = Y[slot]
    if last:
        return 17.30, cy, 0.
    x = 15.58
    y = cy + max(-.98, min(.98, pose[1]-cy))
    return x, y, math.atan2(cy-y, 18.12-x)
