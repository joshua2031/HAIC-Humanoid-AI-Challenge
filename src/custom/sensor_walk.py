"""G1 velocity policy driven by the pelvis IMU and 29 measured joint states."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

MODEL = Path(__file__).resolve().parent / 'gait/g1_29dof_velocity.onnx'
VELOCITY_TOPIC = '/haic/walk_velocity'
SKILL_TARGETS = '/haic/skill_targets'
SKILL_GAINS = '/haic/skill_gains'
READY_TOPIC = '/haic/gait_ready'
PERIOD = .020
SLEW = PERIOD * np.array([1.2, 1.2, 2.4])

# Joint order, calibration and gains from the provided g1_walk_policy_29dof
# contract. Keep the controller independent of the simulator and its callback.
JOINTS = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

DEFAULT_POS = np.array(
    [-0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0,
     0, 0, 0, 0.35, 0.18, 0, 0.87, 0, 0, 0,
     0.35, -0.18, 0, 0.87, 0, 0, 0], dtype=float,
)
KP = np.array(
    [40.179, 99.098, 40.179, 99.098, 28.501, 28.501,
     40.179, 99.098, 40.179, 99.098, 28.501, 28.501,
     40.179, 28.501, 28.501,
     14.251, 14.251, 14.251, 14.251, 14.251, 16.778, 16.778,
     14.251, 14.251, 14.251, 14.251, 14.251, 16.778, 16.778], dtype=float,
)
KD = np.array(
    [2.558, 6.309, 2.558, 6.309, 1.814, 1.814,
     2.558, 6.309, 2.558, 6.309, 1.814, 1.814,
     2.558, 1.814, 1.814,
     0.907, 0.907, 0.907, 0.907, 0.907, 1.068, 1.068,
     0.907, 0.907, 0.907, 0.907, 0.907, 1.068, 1.068], dtype=float,
)
ACTION_SCALE = np.array(
    [0.548, 0.351, 0.548, 0.351, 0.439, 0.439,
     0.548, 0.351, 0.548, 0.351, 0.439, 0.439,
     0.548, 0.439, 0.439,
     0.439, 0.439, 0.439, 0.439, 0.439, 0.075, 0.075,
     0.439, 0.439, 0.439, 0.439, 0.439, 0.075, 0.075], dtype=float,
)


def release_skill(gains_publisher):
    """Release all joints on the private gains stream after the controller exits."""
    from sensor_msgs.msg import JointState
    gains_publisher.publish(JointState())


def mark_skill_end(target, sensor_time):
    """Mark the last full pose on the private skill stream as a zero-rate goal.

    Only a normally completed motion supplies terminal velocities. Keeping them
    on the last position message prevents a separate completion event racing it.
    """
    if len(target.name) != len(JOINTS) or set(target.name) != set(JOINTS):
        raise ValueError("A terminal pose must cover all joints")
    ns = round(sensor_time * 1_000_000_000)
    target.header.stamp.sec, target.header.stamp.nanosec = divmod(ns, 1_000_000_000)
    target.velocity = [0.] * len(JOINTS)


class SensorWalk:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(MODEL), options, providers=['CPUExecutionProvider'])
        obs, = self.session.get_inputs()
        target, = self.session.get_outputs()
        if obs.shape != [1, 98] or target.shape != [1, 29]:
            raise ValueError('Expected the supplied 98-input, 29-output velocity policy')
        self.input_name = obs.name
        self.output_name = target.name
        self.reset()

    def reset(self):
        self.last_imu = None
        self.down = None
        self.gyro = np.zeros(3)
        self.reset_gait()

    def reset_gait(self):
        self.cmd = np.zeros(3)
        self.phase = 0.
        self.action = np.zeros(29, dtype=np.float32)
        self.last_step = None

    def imu(self, stamp, gyro, accel, *, max_gap=.10):
        gyro, accel = np.asarray(gyro, float), np.asarray(accel, float)
        if not np.isfinite(stamp) or not np.isfinite(gyro).all() or not np.isfinite(accel).all():
            self.reset()
            return
        if self.last_imu is not None and stamp == self.last_imu:
            return
        dt = 0. if self.last_imu is None else stamp - self.last_imu
        if dt < 0. or dt > max_gap:
            self.reset()
        rate = .5 * (self.gyro + gyro) if dt > .025 else gyro
        self.last_imu = stamp
        self.gyro = gyro.copy()
        norm = np.linalg.norm(accel)
        if self.down is None:
            if 9.0 < norm < 10.6 and np.linalg.norm(gyro) < .25:
                self.down = -accel / norm
            return
        # Gravity in the rotating pelvis frame. Reject impacts and free fall.
        self.down = Rotation.from_rotvec(-rate * dt).apply(self.down)
        if 8.5 < norm < 11.1 and np.linalg.norm(gyro) < 1.:
            self.down -= (.45 * dt) * (self.down + accel / norm)
        self.down /= np.linalg.norm(self.down)

    def step(self, stamp, q, dq, command):
        if not math.isfinite(stamp) or self.down is None or abs(self.last_imu - stamp) > .016:
            return None
        if self.last_step is not None:
            gap = stamp - self.last_step
            if gap < .012:
                return None
            if gap > .10:
                self.reset_gait()
        self.last_step = stamp
        if not np.any(self.cmd):
            # Use a repeatable first foot regardless of time spent standing.
            self.phase = 0.
        self.cmd += np.clip(np.asarray(command) - self.cmd, -SLEW, SLEW)
        self.phase = (self.phase + PERIOD / .6) % 1.
        obs = np.zeros(98, dtype=np.float32)
        obs[:3] = self.gyro
        obs[3:6] = self.down
        obs[6:9] = self.cmd
        if np.linalg.norm(self.cmd) >= .1:
            angle = 2. * math.pi * self.phase
            obs[9:11] = math.sin(angle), math.cos(angle)
        obs[11:40] = q - DEFAULT_POS
        obs[40:69] = dq
        obs[69:] = self.action
        if not np.isfinite(obs).all():
            self.reset_gait()
            return None
        output, = self.session.run([self.output_name], {self.input_name: obs[None]})
        if not np.isfinite(output).all():
            self.reset_gait()
            return None
        self.action[:] = output[0]
        return DEFAULT_POS + ACTION_SCALE * self.action
