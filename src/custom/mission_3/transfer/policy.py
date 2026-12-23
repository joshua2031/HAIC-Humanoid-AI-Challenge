"""154-input motion policy. Runtime inputs are encoders and a raw-IMU estimate.

No MuJoCo imports, simulator state, contact flags or ground-truth odometry.
Quaternion math uses scipy's xyzw convention; motion files store wxyz.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

if __package__:
    from .recovery import Recovery
else:  # Standalone validation tools.
    from recovery import Recovery


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def from_wxyz(q):
    return Rotation.from_quat(np.asarray(q)[..., [1, 2, 3, 0]])


def yaw_of(rotation):
    matrix = rotation.as_matrix()
    return float(np.arctan2(matrix[1, 0], matrix[0, 0]))


class AttitudeEstimator:
    """Gravity initialization, body-rate SO(3) integration, gated gravity fusion.

    Accelerometer correction must be disabled throughout the jumping clip:
    launch acceleration and free fall are not measurements of gravity.
    """
    def __init__(self):
        self.rotation = Rotation.identity()
        self.stamp = None
        self.ready = False
        self.gyro = np.zeros(3)

    def bridge_rotation(self, rates):
        for rate in rates:
            self.rotation = self.rotation * Rotation.from_rotvec(.01 * rate)
            self.stamp += .01
            self.gyro = rate

    def update(self, stamp, gyro, acceleration, correct_gravity=True, *, bridge_limit=None):
        gyro, acceleration = np.asarray(gyro, float), np.asarray(acceleration, float)
        if not np.isfinite(np.r_[stamp, gyro, acceleration]).all():
            raise ValueError("Non-finite IMU input")
        dt = 0. if self.stamp is None else float(stamp - self.stamp)
        if dt < 0 or dt > (bridge_limit if bridge_limit is not None else .15):
            self.ready = False
            self.stamp = None
            return
        rate = .5 * (gyro + self.gyro) if bridge_limit is not None and dt > .025 else gyro
        self.stamp, self.gyro = float(stamp), gyro.copy()
        norm = np.linalg.norm(acceleration)
        gravity_ok = correct_gravity and 8.5 < norm < 11.1 and np.linalg.norm(gyro) < 1.
        if not self.ready:
            if gravity_ok:
                ax, ay, az = acceleration
                self.rotation = Rotation.from_euler("xyz", [
                    np.arctan2(ay, az), np.arctan2(-ax, np.hypot(ay, az)), 0.])
                self.ready = True
            return
        self.rotation = self.rotation * Rotation.from_rotvec(rate * dt)
        if gravity_ok and dt > 0:
            measured_up = acceleration / norm
            expected_up = self.rotation.inv().apply([0., 0., 1.])
            correction = np.cross(measured_up, expected_up)
            self.rotation = self.rotation * Rotation.from_rotvec(correction * min(.02, dt * .8))

    def correct_yaw(self, yaw):
        """LiDAR wall-registration yaw, never simulator yaw."""
        if self.ready:
            error = (float(yaw) - yaw_of(self.rotation) + np.pi) % (2*np.pi) - np.pi
            self.rotation = Rotation.from_euler("z", error) * self.rotation


class JumpPolicy:
    def __init__(self, manifest_path):
        self.manifest_path = Path(manifest_path).resolve()
        self.manifest = json.loads(self.manifest_path.read_text())
        m = self.manifest
        if m.get("schema_version") != 1 or m.get("observation_contract") != "g1_mjlab_tracking_154_v1":
            raise ValueError("Unsupported bundle/observation contract")
        for key in ("onnx","motion","footprints","feedback"):
            if key in m and m[key] not in m["sha256"]:
                raise ValueError(f"Missing integrity hash for {key}")
        root = self.manifest_path.parent
        for name, digest in m["sha256"].items():
            path = (root / name).resolve()
            if not path.is_relative_to(root) or file_sha256(path) != digest:
                raise ValueError(f"Policy bundle file/hash mismatch: {name}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(root / m["onnx"]), options,
                                           providers=["CPUExecutionProvider"])
        inputs = {i.name: i for i in self.session.get_inputs()}
        outputs = {i.name: i for i in self.session.get_outputs()}
        if "obs" not in inputs or inputs["obs"].shape != [1, 154] or outputs["actions"].shape != [1, 29]:
            raise ValueError("Expected obs[1,154] -> actions[1,29]")
        if set(inputs) not in ({"obs"}, {"obs", "time_step"}):
            raise ValueError(f"Unexpected ONNX inputs: {list(inputs)}")
        self.time_input = inputs.get("time_step")
        with np.load(root / m["motion"], allow_pickle=False) as motion:
            self.qref = motion["joint_pos"].astype(np.float32)
            self.dqref = motion["joint_vel"].astype(np.float32)
            body_names = list(motion["body_names"])
            self.anchor_ref = from_wxyz(motion["body_quat_w"][:, body_names.index("torso_link")])
            self.root_ref = from_wxyz(motion["body_quat_w"][:, body_names.index("pelvis")])
            self.root_positions = motion["body_pos_w"][:, body_names.index("pelvis")].copy()
            self.hz = float(motion["fps"].reshape(-1)[0])
            names = list(motion["joint_names"])
        self.names = list(m["joint_names"])
        if len(self.names) != 29 or len(set(self.names)) != 29 or names != self.names:
            raise ValueError("Motion/actor joint order mismatch")
        if self.qref.shape != (len(self.dqref), 29) or abs(self.hz - 50.) > 1e-6:
            raise ValueError("This controller requires a 29-DoF, 50-Hz motion")
        if not np.isfinite(np.r_[self.qref.ravel(), self.dqref.ravel()]).all():
            raise ValueError("Non-finite reference")
        self.default, self.scale, self.kp, self.kd = [np.asarray(m[key], np.float32) for key in
            ("default_joint_pos", "action_scale", "joint_stiffness", "joint_damping")]
        if any(a.shape != (29,) or not np.isfinite(a).all() for a in (self.default, self.scale, self.kp, self.kd)):
            raise ValueError("Invalid control metadata")
        if np.any(self.scale <= 0) or np.any(self.kp <= 0) or np.any(self.kd < 0):
            raise ValueError("Invalid action scale/gains")
        if "entry" in m:
            entry=m["entry"]
            center=np.asarray(entry.get("joint_center",self.qref[0]),float)
            quat=np.asarray(entry.get("root_quat_wxyz",[1.,0.,0.,0.]),float)
            if center.shape!=(29,) or quat.shape!=(4,) or not np.isfinite(np.r_[center,quat]).all():
                raise ValueError("Invalid entry-state calibration")
            if abs(np.linalg.norm(quat)-1.)>.01:
                raise ValueError("Entry quaternion must be normalised")
        self.waist = [self.names.index(f"waist_{axis}_joint") for axis in ("yaw", "roll", "pitch")]
        self.recovery = Recovery.load(root,m,len(self.qref)) if "feedback" in m else None
        self.previous_action = np.zeros(29, np.float32)
        self.alignment = Rotation.identity()

    def reset(self, measured_root_yaw):
        self.previous_action.fill(0.)
        self.alignment = Rotation.from_euler("z", measured_root_yaw - yaw_of(self.root_ref[0]))

    def entry_errors(self, q, rotation):
        entry = self.manifest.get("entry",{})
        center = np.asarray(entry.get("joint_center",self.qref[0]),float)
        ref = from_wxyz(entry["root_quat_wxyz"]) if "root_quat_wxyz" in entry else self.root_ref[0]
        expected = Rotation.from_euler("z",yaw_of(rotation)-yaw_of(ref))*ref
        return float(np.sqrt(np.mean((q-center)**2))), float((expected.inv()*rotation).magnitude())

    def observation(self, frame, joint_position, joint_velocity, gyro, root_rotation):
        frame = int(np.clip(frame, 0, len(self.qref)-1))
        q, dq, gyro = map(lambda x: np.asarray(x, float), (joint_position, joint_velocity, gyro))
        if q.shape != (29,) or dq.shape != (29,) or gyro.shape != (3,):
            raise ValueError("Encoder/gyro shape mismatch")
        # G1 waist joints have identity fixed rotations: yaw(Z), roll(X), pitch(Y).
        torso = root_rotation * Rotation.from_euler("ZXY", q[self.waist])
        relative = torso.inv() * self.alignment * self.anchor_ref[frame]
        obs = np.concatenate((self.qref[frame], self.dqref[frame],
                              relative.as_matrix()[:, :2].reshape(6), gyro,
                              q - self.default, dq, self.previous_action)).astype(np.float32)
        if obs.shape != (154,) or not np.isfinite(obs).all():
            raise ValueError("Invalid policy observation")
        return obs

    def step(self, frame, joint_position, joint_velocity, gyro, root_rotation):
        frame = int(np.clip(frame, 0, len(self.qref)-1))
        feed = {"obs": self.observation(frame, joint_position, joint_velocity, gyro, root_rotation)[None]}
        if self.time_input is not None:
            dtype = np.int64 if "int64" in self.time_input.type else np.float32
            feed["time_step"] = np.array([[frame]], dtype=dtype)
        action = self.session.run(["actions"], feed)[0][0]
        if action.shape != (29,) or not np.isfinite(action).all():
            raise ValueError("Non-finite/invalid policy action")
        self.previous_action[:] = action
        target = self.default + self.scale * action
        if self.recovery is not None:
            # The ONNX history contains raw actor outputs, before correction.
            target = target + self.recovery.command(frame,joint_position,joint_velocity,gyro,root_rotation)
        return target
