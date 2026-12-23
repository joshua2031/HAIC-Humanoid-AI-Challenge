#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import os
import time
import numpy as np
from scipy.spatial.transform import Rotation

from mission_api import MissionResult, run_standalone  # noqa: E402
from custom.common import AutonomousMission  # noqa: E402
from custom.panda.kinematics import ARM_NAMES, forward, pose_error  # noqa: E402
from custom.panda.policy import CartesianPolicy  # noqa: E402
from custom.panda.sequence import stages  # noqa: E402
from custom.panda.vision import TableCamera  # noqa: E402
from custom.panda.feedback import correction, estimate  # noqa: E402


class Mission5(AutonomousMission):
    MISSION = 5
    # _move already requires three stable samples before starting this timer.
    RELEASE_HOLD_S = .30
    RETRACT_LIFT_M = .10
    MAX_SAMPLE_GAP_NS = 300_000_000  # Three nominal 100 ms control periods.

    def __init__(self) -> None:
        super().__init__()
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64MultiArray

        self._JointState = JointState
        self._Action = Float64MultiArray
        self._action_pub = self.create_publisher(Float64MultiArray, "/panda/eef_delta_command", 10)
        self._record = []
        self._joint_stamp = None
        self._joint_seen = 0.
        self._last_grip = -1.

    def _joints(self):
        message = self.latest("/panda/joint_states", self._JointState, timeout=2.)
        if message is None:
            return None
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        if self._joint_stamp is not None and stamp < self._joint_stamp:
            return None
        measured = dict(zip(message.name, message.position))
        if (len(measured) != len(message.name) or len(message.position) != len(message.name)
                or not all(name in measured for name in ARM_NAMES)):
            return None
        q = np.array([measured[name] for name in ARM_NAMES])
        if not np.isfinite(q).all():
            return None
        if stamp != self._joint_stamp:
            self._joint_stamp, self._joint_seen = stamp, time.monotonic()
        return q if time.monotonic() - self._joint_seen <= 1.5 else None

    def _base_rotation(self):
        # Fixed base yaw in the public eef_delta_command contract.
        return Rotation.from_euler("z", -90., degrees=True).as_matrix()

    def _move(self, policy, target, closed, base_rotation, *, timeout=25., hold=0., precision=False):
        deadline, stable, reached = time.monotonic() + timeout, 0, None
        previous = self._joint_stamp
        hold_ns = round(hold * 1_000_000_000)
        last_error = None
        while time.monotonic() < deadline:
            q = self._joints()
            stamp = self._joint_stamp
            if q is None:
                stable, reached = 0, None
                time.sleep(.02)
                continue
            # Read-only geometry checks may reuse a snapshot. Each movement
            # command and each stability vote needs a new encoder timestamp.
            if previous is not None:
                if stamp <= previous:
                    time.sleep(.02)
                    continue
                if stamp - previous > self.MAX_SAMPLE_GAP_NS:
                    stable, reached = 0, None
            previous = stamp
            error = pose_error(forward(q), target)
            last_error = error
            action = policy.act(error, closed)
            # EEF actions are relative to the current measured hand pose.
            # Taper the velocity gain as the arm approaches a waypoint.
            distance = float(np.linalg.norm(error[:3]))
            travel = float(np.clip((distance - .035) / .055, 0., 1.))
            if precision:
                # Keep the original limit for insertion and finger contact.
                cap = .12 if closed else .12 + .18 * travel
            else:
                gain = 2.0 if closed else 2.35
                action[:3] *= 1. + (gain - 1.) * travel
                cap = .28 + ((0.65 if closed else 0.78) - .28) * travel
            action[:3] *= min(1., cap / max(np.linalg.norm(action[:3]), 1e-8))
            action[3:6]*=min(1.,.28/max(np.linalg.norm(action[3:6]),1e-8))
            if np.linalg.norm(error[:3]) < (.004 if precision else .008) and np.linalg.norm(error[3:]) < .075:
                stable += 1
                if stable >= 3:
                    if reached is None:
                        reached = stamp
                    if stamp - reached >= hold_ns:
                        return True
            else:
                stable, reached = 0, None
            # /panda/eef_delta_command is in WORLD coordinates in the actual
            # supplied ROS bridge. The fitted policy uses the Panda base frame.
            world_action = action.copy()
            world_action[:3] = base_rotation @ action[:3]
            world_action[3:6] = base_rotation @ action[3:6]
            self._action_pub.publish(self._Action(data=world_action.tolist()))
            self._last_grip = float(world_action[6])
            self._record.append((error, bool(closed), action))
            # Commands still require distinct encoder stamps, including after a gap.
            time.sleep(0.04 if precision else 0.025)
        detail = "no fresh joint measurements" if last_error is None else (
            f"position error={np.linalg.norm(last_error[:3]):.4f}m, "
            f"rotation error={np.linalg.norm(last_error[3:]):.4f}rad")
        self.log(f"[mission 5] Cartesian stage timed out: {detail}; "
                 f"target_base_xyz={target[:3, 3].round(4).tolist()}")
        return False

    def _observe_task(self, timeout=12.):
        camera, found = TableCamera(), []
        last_stamp = -1.
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            frame = self.image("/panda/agentview/image_raw", timeout=2.)
            stamp = self._image_stamps.get('/panda/agentview/image_raw', (-1.,))[0]
            if frame is None or stamp <= last_stamp:
                time.sleep(.06)
                continue
            last_stamp = stamp
            detection = camera.detect(frame)
            if detection is not None:
                found.append(detection)
                if len(found) >= 3:
                    positions = np.array([d.pencil for d in found[-3:]])
                    holders = np.array([d.holder for d in found[-3:]])
                    if np.max(np.std(positions, axis=0)) < .015 and np.max(np.std(holders, axis=0)) < .015:
                        detection.pencil = np.median(positions, axis=0)
                        detection.holder = np.median(holders, axis=0)
                        return detection
            time.sleep(.2)
        return None

    def _holding(self):
        message = self.latest("/panda/joint_states", self._JointState, timeout=1.)
        if message is None:
            return False
        positions = [abs(p) for name, p in zip(message.name, message.position)
                     if "finger_joint" in name]
        # Empty closed fingers settle near 0.5mm; a 29mm pencil holds the
        # measured opening near 14mm. This detects dropped/empty grasps.
        return len(positions) >= 2 and float(np.mean(positions)) > .005

    def _finish(self, detail):
        result = self.result()
        result.detail = detail
        return result

    def _held_pencil(self):
        topics = ('/panda/agentview/image_raw','/panda/wrist_camera/image_raw')
        end=time.monotonic()+1.35
        while time.monotonic()<end:
            first,second=(self.image(t,timeout=.7) for t in topics)
            stamps=[self._image_stamps.get(t,(-1.,))[0] for t in topics]
            if (first is not None and second is not None and abs(stamps[0]-stamps[1])<=.16
                    and min(stamps)>getattr(self,'_last_stereo',-1.)):
                joints=self._joints()
                if joints is None:raise ValueError('Missing measured joints')
                self._last_stereo=max(stamps)
                return estimate(first,second,joints)
            time.sleep(.06)
        raise ValueError('No fresh camera pair')

    def _visual_insertion(self, policy, holder, base_rotation):
        """Correct actual held-pencil tilt and place its observed tip in cup."""
        stable=0
        for iteration in range(15):
            if not self._holding():
                return False
            try:
                axis,length,offset=self._held_pencil()
            except ValueError as exc:
                stable=0
                self.log(f'[mission 5] retry camera pair: {exc}')
                time.sleep(.2)
                continue
            q=self._joints()
            if q is None:return False
            hand=forward(q)
            next_pose,ready=correction(hand,holder,axis,length,offset)
            tip=hand[:3,3]+axis*length+offset
            self.log(f'[mission 5] estimated tip delta {(tip-holder).round(3)}, tilt {np.degrees(np.arccos(-axis[2])):.1f}')
            if ready:
                stable+=1
                if stable>=3:
                    break
                time.sleep(.2)
                continue
            stable=0
            if not self._move(policy,next_pose,True,base_rotation,hold=.3,precision=True):
                return False
        else:
            return False
        above=hand.copy()
        # Follow the shaft down so the rim stays clear even when the tip is occluded.
        target=hand.copy()
        target[:2,3]+=holder[:2]-tip[:2]-axis[:2]*(.035/axis[2])
        target[2,3]+=holder[2]-.071-tip[2]
        midway=(above+target)/2
        if not self._move(policy,midway,True,base_rotation,precision=True) or not self._holding():
            return False
        self._capture_stage('visual_above')
        if not self._move(policy, target, True, base_rotation, hold=.7, precision=True):
            return False
        self._capture_stage('visual_insert')
        if not self._holding():
            return False
        if not self._move(policy, target, False, base_rotation,
                          hold=self.RELEASE_HOLD_S, precision=True):
            return False
        self._capture_stage('visual_release')
        # Keep the insertion XY and wrist orientation as the open fingers rise.
        retract = target.copy()
        retract[2, 3] += self.RETRACT_LIFT_M
        if not self._move(policy, retract, False, base_rotation, hold=.7):
            return False
        self._capture_stage('visual_retract')
        return True

    def _capture_stage(self, name):
        """Optional development evidence, consisting only of public sensors."""
        directory = os.environ.get("HAIC_DIAGNOSTICS_DIR")
        if not directory:
            return
        import json
        from PIL import Image as PILImage
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=True)
        frame = self.image("/panda/agentview/image_raw", timeout=1.)
        q = self._joints()
        if frame is not None:
            PILImage.fromarray(frame).save(destination / (name.replace(" ", "_") + ".png"))
        wrist = self.image("/panda/wrist_camera/image_raw", timeout=1.)
        if wrist is not None:
            PILImage.fromarray(wrist).save(destination / (name.replace(" ", "_") + "_wrist.png"))
        if q is not None:
            (destination / (name.replace(" ", "_") + ".json")).write_text(json.dumps({
                "joints": q.tolist(), "eef_base": forward(q).tolist(),
                "holding": self._holding(), "wall_time": time.time(),
            }, indent=2))

    def run(self) -> MissionResult:
        self.begin(5)
        self.stop()
        # The current runner starts the fixed Panda in its task room.
        try:
            policy = CartesianPolicy()
            self.log("[mission 5] local CPU Cartesian BC cartesian_bc.npz")
            base_rotation = self._base_rotation()
            joints = self._joints()
            if joints is None:
                return self._finish("Panda joint measurements unavailable")
            clear_view = forward(joints)
            clear_view[2, 3] = max(.44, clear_view[2, 3])
            if not self._move(policy, clear_view, False, base_rotation, timeout=20., hold=.2):
                return self._finish("Panda could not clear the camera view")
            return self._attempt(policy,base_rotation,clear_view)
        finally:
            self.stop()
            self._action_pub.publish(self._Action(data=[0., 0., 0., 0., 0., 0., self._last_grip]))
            self._save_recording()

    def _attempt(self,policy,base_rotation,clear_view):
        for attempt in range(3):
            if attempt:
                self.log(f'[mission 5] re-observing after empty grasp, attempt {attempt+1}')
                q=self._joints()
                if q is None:return self._finish('Missing joints before retry')
                lift=forward(q)
                lift[2,3]=max(.22,lift[2,3])
                if not self._move(policy,lift,False,base_rotation,hold=.25) or not self._move(
                    policy,clear_view,False,base_rotation,hold=.35):
                    return self._finish('Regrasp retreat failed')
            self._capture_stage("00_clear_view")
            observation = self._observe_task()
            if observation is None:
                return self._finish("Pencil/holder not reliably detected in Panda RGB")
            self.log(f"[mission 5] RGB pencil={observation.pencil.round(3)}, "
                     f"holder={observation.holder.round(3)}; "
                     "using trained synthetic Cartesian BC baseline")
            retry=False
            for stage in stages(observation.pencil, observation.holder, observation.axis_xy):
                if stage.name in ("approach","grasp height","close","lift"):
                    stage.pose[:2,3]+=(observation.pencil[:2]-stage.pose[:2,3])*(.05+.06*attempt)
                if stage.name=="align above opening":
                    stage.pose[2,3]=observation.holder[2]+.295
                if stage.name in ("approach","grasp height","close","lift","align above opening"):
                    if stage.pose[:3,0] @ clear_view[:3,0] < 0:
                        stage.pose[:3,:2]*=-1
                if stage.name == 'insert':
                    try:
                        inserted = self._visual_insertion(policy, observation.holder, base_rotation)
                    except ValueError as error:
                        return self._finish(f'Held-pencil visual alignment unavailable: {error}')
                    if not inserted:
                        return self._finish('Held-pencil visual insertion did not finish')
                    break
                self.log(f"[mission 5] {stage.name}")
                if not self._move(policy, stage.pose, stage.closed, base_rotation,
                                  hold={"lift": 0.9, "align above opening": 0.55}.get(stage.name, stage.hold),
                                  precision=stage.name in ("grasp height", "close")):
                    return self._finish(f"Panda stage failed: {stage.name}")
                self._capture_stage(stage.name)
                if stage.name in ("close", "lift", "align above opening") and not self._holding():
                    retry=True
                    break
            if retry:continue
            time.sleep(0.6)
            return self._finish("Learned Cartesian policy finished; referee determines insertion")
        return self._finish('Could not retain pencil after three attempts')

    def _save_recording(self):
        # Optional logged policy inputs/actions for corrected demonstration
        # training. Opt-in path remains inside custom/ for portability.
        if os.environ.get("HAIC_PANDA_RECORD") == "1" and self._record:
            target = Path(__file__).resolve().parents[1] / "panda" / "recordings"
            target.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target / f"rollout_{time.time_ns()}.npz",
                                errors=np.array([x[0] for x in self._record]),
                                closed=np.array([x[1] for x in self._record]),
                                actions=np.array([x[2] for x in self._record]))



if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission5))
