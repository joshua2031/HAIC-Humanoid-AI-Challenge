"""Single G1 joint publisher for walking, balance, and temporary skill targets."""
from __future__ import annotations

import signal
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Empty

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from custom.mission_6.stance import TOPIC as STANCE_TOPIC, widen_swing
from custom import skill_window
from custom.sensor_walk import (DEFAULT_POS, JOINTS, KD, KP, READY_TOPIC, SKILL_GAINS,
                                SKILL_TARGETS, VELOCITY_TOPIC, SensorWalk)

HANDOFF_S = .17
HOLD_INTERVAL_S = .08
MAX_REST_HOLD_S = .50
# Shoulders still trail their neutral targets by about 0.25 rad after a kick.
# Keep the tighter bound on both legs and all three waist joints.
HOLD_ERROR_RAD = np.array([.20] * 15 + [.30] * 14)


def stamp(msg):
    t = msg.header.stamp
    return t.sec + t.nanosec * 1e-9


def hold_rates(gyro):
    # A small rotation about the vertical axis can persist after foot contact.
    return np.linalg.norm(gyro[:2]) < .8 and np.linalg.norm(gyro) < .95


def joint_indices(names):
    if not names or len(names) != len(set(names)):
        raise ValueError('Empty or repeated joint names')
    return [JOINTS.index(name) for name in names]


def vector(values, size):
    result = np.asarray(values, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError('Invalid joint data')
    return result


def restart_down(q):
    """Estimate gravity on the level restart floor using both leg chains.

    The first accelerometer sample after foot impact can include substantial
    horizontal acceleration. Require a near-neutral pose and matching sole
    angles before using the small-angle hip, knee and ankle estimate once.
    """
    legs = q[:12].reshape(2, 6)
    rp = -np.column_stack((legs[:, 1] + legs[:, 5], legs[:, [0, 3, 4]].sum(axis=1)))
    mean = rp.mean(axis=0)
    if (np.max(abs(q[:12] - DEFAULT_POS[:12])) > .25
            or np.linalg.norm(rp[0] - rp[1]) > .11 or np.linalg.norm(mean) > .17):
        return None
    return -Rotation.from_euler('xy', mean).as_matrix()[2]


class GaitNode(Node):
    def __init__(self):
        super().__init__('haic_gait')
        self.walk = SensorWalk()
        config = yaml.safe_load(Path(__file__).with_name('robot.yaml').read_text())
        limits = config['walking']['max_vel']
        self.limits = vector([limits[key] for key in ('vx', 'vy', 'wz')], 3)
        if (self.limits <= 0.).any():
            raise ValueError('Walking limits must be positive')
        self.targets = self.create_publisher(JointState, '/g1/joint_command', 1)
        self.gains = self.create_publisher(JointState, '/g1/joint_gains', 1)
        self.ready = self.create_publisher(Empty, READY_TOPIC, 1)
        self.count = self.direct_count = 0
        self.reset()
        self.create_subscription(Imu, '/imu', self.on_imu, qos_profile_sensor_data)
        self.create_subscription(JointState, '/joint_states', self.on_joints, 2)
        self.create_subscription(Empty, STANCE_TOPIC, self.prepare_stance, 1)
        self.create_subscription(Twist, VELOCITY_TOPIC, self.on_velocity, 1)
        self.create_subscription(JointState, SKILL_GAINS, self.on_gains, 1)
        self.create_subscription(JointState, SKILL_TARGETS, self.on_skill, 1)
        self.create_subscription(skill_window.JointTrajectory, skill_window.TOPIC, self.on_trajectory, 1)
        self.create_subscription(Clock, '/clock', self.on_clock, 1)
        self.create_subscription(Empty, '/g1/respawned', self.reset, 10)
        self.get_logger().info('G1 sensor gait waiting for pelvis IMU and 29 encoders')

    def prepare_stance(self, _msg):
        self.stance_until = time.monotonic()+.15

    def stop(self, _msg=None):
        self.stance_until = -np.inf
        self.velocity = np.zeros(3)
        self.requested = -np.inf

    def reset(self, _msg=None):
        # A queued IMU from the fallen body can precede the first upright
        # reading after a reset. Do not seed the walking policy from it.
        self.await_upright = _msg is not None or getattr(self, 'await_upright', False)
        self.await_base = _msg is not None or getattr(self, 'await_base', False)
        self.walk.reset()
        self.stop()
        self.latest = self.pending = self.last_rates = None
        self.window = skill_window.Window()
        self.clock_time = -np.inf
        self.relevel = False
        self.rest_pose = None
        self.rest_confirmed = self.rest_sent = -np.inf
        self.joint_time = self.sensor_wall = -np.inf
        self.direct_until = -np.inf
        self.next_hold = np.inf
        self.skill_pose = self.skill_gains = None
        self.restore_gains = True
        self.last_ready = -np.inf
        if _msg is not None:
            # Only the official respawn event can request this posture. Replace
            # a queued target from the fall while awaiting fresh sensor pairs.
            self.publish_gains(KP, KD)
            self.targets.publish(JointState(name=list(JOINTS), position=DEFAULT_POS.tolist()))

    def on_velocity(self, msg):
        values = np.array([msg.linear.x, msg.linear.y, msg.angular.z])
        now = time.monotonic()
        age = now - self.sensor_wall
        if self.skill_pose is not None or not np.isfinite(values).all() or age > .65:
            self.stop()
            return
        if age > .15:
            # Slow rendering can separate two consecutive encoder samples by
            # several wall-clock callbacks. Only renew a live request, never
            # start, reverse or accelerate on stale data. A fresh, paired IMU
            # and encoder observation is still required to issue a target.
            if now - self.requested > .12:
                self.stop()
                return
            same = self.velocity * values > 0.
            values = np.where(same, np.sign(values)*np.minimum(abs(self.velocity), abs(values)), 0.)
        self.velocity = np.clip(values, -self.limits, self.limits)
        self.requested = now

    def on_imu(self, msg):
        t = stamp(msg)
        bridging = self.window.start <= t <= self.window.start + skill_window.SAMPLE_LIMIT
        # The last paired encoder may precede the last IMU tick by 10 ms.
        holding = self.rest_pose is not None and 0 <= t - self.rest_confirmed <= MAX_REST_HOLD_S + .015
        max_gap = skill_window.SAMPLE_LIMIT if bridging or holding else .10
        if (bridging or holding) and self.walk.last_imu is not None and t - self.walk.last_imu > .025:
            # During a confirmed hold the soles may tilt together as the
            # body rocks back. Preserve the measured change in attitude.
            self.relevel = bridging
        if self.walk.last_imu is not None and (t < self.walk.last_imu or t-self.walk.last_imu > max_gap):
            self.reset()
        g, a = msg.angular_velocity, msg.linear_acceleration
        if self.await_upright:
            if not (a.z > 8.5 and np.hypot(a.x, a.y) < 2.5
                    and np.linalg.norm([g.x, g.y, g.z]) < .25):
                self.pending = None
                return
        self.walk.imu(t, (g.x, g.y, g.z), (a.x, a.y, a.z), max_gap=max_gap)
        if self.rest_pose is not None and not self.hold_supported(self.rest_pose):
            self.rest_pose = None
        if self.walk.down is not None:
            self.await_upright = False
        if self.walk.last_imu is None:
            self.reset()
            return
        self.advance()
        if self.window.start <= t <= self.window.start + skill_window.SAMPLE_LIMIT and t - self.clock_time > .025:
            self.fill_gap(t)

    def on_joints(self, msg):
        t = stamp(msg)
        if t <= self.joint_time:
            return
        try:
            names = {name: i for i, name in enumerate(msg.name)}
            if len(names) != len(msg.name):
                raise ValueError('Duplicate encoder names')
            ids = [names[name] for name in JOINTS]
            q = vector(msg.position, len(names))[ids]
            dq = vector(msg.velocity, len(names))[ids]
        except (KeyError, ValueError):
            self.pending = None
            self.next_hold = np.inf
            self.window = skill_window.Window()
            self.rest_pose = None
            self.stop()
            return
        if self.rest_pose is not None and (np.max(abs(dq)) >= 2.5
                                           or np.any(abs(q - self.rest_pose) >= HOLD_ERROR_RAD)):
            self.rest_pose = None
        # A missing encoder burst must not inject a walk target into a jump
        # before the active skill's own 170 ms handoff. IMU loss resets both.
        if t - self.joint_time > .10 and t >= self.direct_until:
            self.walk.reset_gait()
            self.stop()
            self.skill_pose = None
            self.direct_until = -np.inf
            self.next_hold = np.inf
            self.restore_gains = True
        self.joint_time = t
        self.pending = q, dq
        self.advance()

    def clear_skill_requests(self):
        self.skill_gains = None
        self.next_hold = np.inf
        self.window = skill_window.Window()
        self.rest_pose = None

    def on_gains(self, msg):
        # The skill owner releases its own gains on the same ordered team
        # stream. Cancel queued poses even if it exited before the first target.
        # For an active motion, advance() still restores KP/KD on a sensor pair.
        if not msg.name and not msg.position and not msg.velocity and not msg.effort:
            self.stop()
            self.clear_skill_requests()
            return
        # Store the requested gains until the first skill target. The cliff
        # player announces them before walking up to its first jump.
        try:
            ids = joint_indices(msg.name)
            kp, kd = KP.copy(), KD.copy()
            kp[ids] = vector(msg.position, len(ids))
            kd[ids] = vector(msg.velocity, len(ids))
            if (kp < 0).any() or (kd < 0).any():
                raise ValueError('Negative joint gains')
        except ValueError:
            self.clear_skill_requests()
            return
        self.skill_gains = kp, kd

    def publish_gains(self, kp, kd):
        self.gains.publish(JointState(name=list(JOINTS), position=kp.tolist(), velocity=kd.tolist()))

    def on_clock(self, msg):
        t = msg.clock.sec + msg.clock.nanosec * 1e-9
        if t < self.clock_time:
            self.reset()
        self.clock_time = t
        self.fill_gap(t)

    def fill_gap(self, t):
        # No wall-clock timers. A paused simulator must also pause the motion.
        if self.skill_pose is not None and t < self.direct_until:
            forecast = self.window.due(t)
            if forecast is not None:
                self.targets.publish(JointState(name=list(JOINTS), position=forecast.tolist()))
                # Extend only while the relay is actually delivering the
                # committed motion. Neither expiry nor sensor time rolls on.
                expires = self.window.start + skill_window.SAMPLE_LIMIT + .005
                self.direct_until = max(self.direct_until, min(t + .06, expires))
                return
        # A stationary pose may be held through a longer outage. A hold
        # never renews either the sensor timestamp or the takeover deadline.
        if (self.rest_pose is not None and .045 <= t - self.rest_confirmed <= MAX_REST_HOLD_S
                and t - self.rest_sent >= HOLD_INTERVAL_S - 1e-6):
            self.targets.publish(JointState(name=list(JOINTS), position=self.rest_pose.tolist()))
            self.rest_sent = t
            self.next_hold = max(self.next_hold, t + HOLD_INTERVAL_S)
            self.stop()

    def hold_supported(self, target):
        if self.walk.down is None or not hold_rates(self.walk.gyro):
            return False
        speed = np.max(abs(self.last_rates))
        error = abs(self.latest - target)
        if speed >= 2.5 or not np.all(error < HOLD_ERROR_RAD):
            return False
        if self.walk.down[2] < -.97:
            return True
        # After an IMU interruption the gravity estimate can drift while
        # yaw is still settling. Require much quieter legs and roll/pitch
        # rates before keeping a completed pose in this narrow tilt band.
        return (np.isfinite(self.next_hold) and self.relevel and self.walk.down[2] < -.96
                and np.linalg.norm(self.walk.gyro[:2]) < .25 and speed < 1.
                and np.max(error[:15]) < .10)

    def confirm_rest(self, t, target):
        if not self.hold_supported(target):
            self.rest_pose = None
            return False
        self.rest_pose = target.copy()
        self.rest_confirmed = t
        return True

    def on_trajectory(self, msg):
        t = stamp(msg)
        if (self.skill_gains is None or self.latest is None or np.isfinite(self.next_hold)
                or time.monotonic() - self.sensor_wall > .10
                or not -.04 <= self.joint_time - t <= .04 or self.clock_time - t > .04):
            return
        if not self.window.accept(msg, t):
            return
        self.rest_pose = None
        self.publish_skill(self.window.points[0].copy(), t, False)

    def on_skill(self, msg):
        if (self.latest is None or self.skill_gains is None
                or time.monotonic() - self.sensor_wall > .10):
            return
        try:
            ids = joint_indices(msg.name)
            angles = vector(msg.position, len(ids))
        except ValueError:
            self.next_hold = np.inf
            self.window = skill_window.Window()
            self.rest_pose = None
            return
        # Only the last full, zero-rate goal of an active skill can request
        # a hold. Ignore stale, reordered or duplicate completion messages.
        terminal = len(msg.velocity) != 0
        if terminal and (self.skill_pose is None or self.joint_time >= self.direct_until
                         or np.isfinite(self.next_hold) or len(ids) != len(JOINTS)
                         or len(msg.velocity) != len(ids) or any(msg.velocity)
                         or not -.04 <= self.joint_time - stamp(msg) <= .06
                         or np.max(abs(angles - DEFAULT_POS[ids])) > .15):
            return
        self.window = skill_window.Window()
        self.rest_pose = None
        target = self.latest.copy() if self.skill_pose is None else self.skill_pose.copy()
        target[ids] = angles
        self.publish_skill(target, self.joint_time, terminal)

    def publish_skill(self, target, t, terminal):
        if self.skill_pose is None:
            self.stop()
            self.walk.reset_gait()
            self.publish_gains(*self.skill_gains)
            self.restore_gains = True
        self.skill_pose = target
        self.targets.publish(JointState(name=list(JOINTS), position=self.skill_pose.tolist()))
        self.direct_count += 1
        # Resume on fresh encoders before the official 200 ms release timeout.
        self.direct_until = t + HANDOFF_S
        self.next_hold = t + HOLD_INTERVAL_S if terminal else np.inf
        if terminal and self.confirm_rest(t, target):
            self.rest_sent = t

    def advance(self):
        t = self.joint_time
        if self.pending is None or self.walk.down is None or self.walk.last_imu < t - .003:
            return
        q, dq = self.pending
        self.pending = None
        if self.walk.last_imu - t > .016:
            self.stop()
            return
        if self.relevel and (np.isfinite(self.next_hold) or t >= self.direct_until):
            # During flight gravity cannot correct the missing rotations.
            # Re-level once both soles and measured rates agree at rest.
            down = restart_down(q)
            if down is not None and np.linalg.norm(self.walk.gyro) < .8 and np.max(abs(dq)) < 2.5:
                self.walk.down = down
                self.relevel = False
        if self.await_base:
            down = restart_down(q)
            if down is None:
                self.stop()
                return
            self.walk.down = down
            self.await_base = False
        now = time.monotonic()
        self.sensor_wall = now
        self.latest = q
        self.last_rates = dq
        if t < self.direct_until:
            # A new, paired IMU/encoder sample must confirm that the body is
            # upright and following the final pose. Never renew direct_until.
            if (np.isfinite(self.next_hold) and self.skill_pose is not None
                    and self.confirm_rest(t, self.skill_pose) and t + 1e-6 >= self.next_hold):
                self.targets.publish(JointState(name=list(JOINTS), position=self.skill_pose.tolist()))
                self.next_hold = t + HOLD_INTERVAL_S
                self.rest_sent = t
            return
        if self.restore_gains:
            self.window = skill_window.Window()
            self.next_hold = np.inf
            self.skill_pose = None
            self.publish_gains(KP, KD)
            self.restore_gains = False
        if now - self.requested > .25:
            self.stop()
        target = self.walk.step(t, q, dq, self.velocity)
        if target is None:
            self.stop()
            return
        if now < self.stance_until and .10 <= self.velocity[0] <= .18:
            target = widen_swing(target, q, self.walk.down)
        self.targets.publish(JointState(name=list(JOINTS), position=target.tolist()))
        self.rest_pose = None
        if (not self.velocity.any() and not self.walk.cmd.any()
                and np.all(abs(target - DEFAULT_POS) < HOLD_ERROR_RAD) and self.confirm_rest(t, target)):
            self.rest_sent = t
        self.count += 1
        if self.count == 1:
            self.get_logger().info('Sensor gait active, /imu + /joint_states -> 29 joint targets')
        if now - self.last_ready > .10 and self.targets.get_subscription_count():
            self.ready.publish(Empty())
            self.last_ready = now


def main():
    rclpy.init()
    node = GaitNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        print(f'[gait] sensor frames={node.count}, skill targets={node.direct_count}', flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
