"""Short, sensor-timed trajectories shared by the skill and gait nodes."""
import math

import numpy as np
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from custom.sensor_walk import JOINTS, PERIOD


TOPIC = '/haic/skill_trajectory'
STEPS = 25
HORIZON = STEPS * PERIOD
# /clock and the IMU run twice as fast as the encoders. A 500 ms
# interruption can put the next measured pair one encoder period later.
# Only allow that period for receipt. No predicted commands are added.
SAMPLE_LIMIT = HORIZON + PERIOD + .005
STEP_NS = round(PERIOD * 1e9)


def trajectory(t, current, following):
    """Point zero uses current feedback. Only a committed action may supply future poses."""
    msg = JointTrajectory(joint_names=list(JOINTS))
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(round(t * 1e9), 10**9)
    for i, pose in enumerate((current, *following)):
        point = JointTrajectoryPoint(positions=pose.tolist())
        point.time_from_start.nanosec = i * STEP_NS
        msg.points.append(point)
    return msg


class Window:
    """One replaceable trajectory, never a backlog of commands."""
    def __init__(self):
        self.start = -math.inf
        self.points = ()
        self.sent = 0

    def accept(self, msg, t):
        if (t <= self.start or tuple(msg.joint_names) != JOINTS
                or not 1 <= len(msg.points) <= STEPS + 1):
            return False
        for i, point in enumerate(msg.points):
            dt = point.time_from_start
            if dt.sec or dt.nanosec != i * STEP_NS or len(point.positions) != len(JOINTS):
                return False
        values = np.asarray([point.positions for point in msg.points])
        if not np.isfinite(values).all():
            return False
        self.points = values
        self.start = t
        self.sent = 0
        return True

    def due(self, now):
        # Give normal feedback one 100 Hz clock tick to arrive. After the
        # first missed deadline, keep the original phase until feedback resumes.
        age = now - self.start
        if age > HORIZON + .001 or age < PERIOD + .007 and not self.sent:
            return None
        index = math.floor((age + .0025) / PERIOD)
        if self.sent < index < len(self.points):
            self.sent = index
            return self.points[index]
        return None
