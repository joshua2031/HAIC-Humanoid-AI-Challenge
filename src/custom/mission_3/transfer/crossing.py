"""Sensor-only approach, three learned two-foot jumps and east connector walks."""

import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

from custom.geometry import cloud_xyz, wrap
from custom.sensor_walk import DEFAULT_POS
from custom.skill_window import SAMPLE_LIMIT

from .broad_jump import Motion
from .course_scan import FLOOR_NORTH, FLOOR_SOUTH, LANDING, Layout, fit, floor
from .driver import LOCATION, Driver
from .policy import AttitudeEstimator
from .ros_player import Player, stamp

ZERO = (0.0, 0.0, 0.0)
SOUTH = -math.pi / 2
STANDOFF = 0.34


def launch_goal(lip):
    """Stand 34 cm short of the near edge, on the east side."""
    return 12.39, round(float(lip) + STANDOFF, 2)


def wide_final_gap(lips):
    """The south landing has a fixed end. Its north edge bounds the last gap."""
    return lips is not None and float(lips[-1]) - (FLOOR_SOUTH + LANDING) >= 0.74


def uneven_stance(q):
    """Detect unusually narrow, staggered or twisted feet after braking.

    The limits are in radians, measured on the two hip/knee encoder chains.
    Holding still longer does not move a planted foot into a better position.
    """
    width = q[1] - q[7]
    stagger = abs(0.5 * (q[0] - q[6]) + 0.25 * (q[3] - q[9]))
    return (
        stagger > 0.045
        or (width < -0.098 and stagger > 0.022)
        or width < -0.123
        or abs(q[1] + q[7]) > 0.046
        or abs(q[2] - q[8]) > 0.105
        or abs(q[2] + q[8]) > 0.065
    )


class JumpDriver(Driver):
    """Sensor and policy state for the duration of one cliff traversal."""

    def __init__(self):
        self.policy = Motion(LOCATION / "broad_jump.npz")
        self.imu = AttitudeEstimator()
        self.n = 0
        self.frame = -1
        self.phase = "walk"
        self.preview_sent = False
        self.walk_ticks = 1

    def gate(self):
        return (
            self.imu.ready
            and self.imu.rotation.as_matrix()[2, 2] > 0.985
            and np.linalg.norm(self.imu.gyro) < 0.35
            and np.max(abs(self.dq)) < 1.0
            and np.sqrt(np.mean((self.q - DEFAULT_POS) ** 2)) < 0.12
        )

    def loaded(self):
        # Residual fore-aft rocking after braking changes the time of toe-off.
        # walk_to requires five consecutive quiet observations before loading.
        rate = self.imu.gyro
        return (
            self.gate()
            and abs(rate[0]) < 0.13
            and abs(rate[1]) < 0.11
            and np.linalg.norm(rate) < 0.21
            and np.max(abs(self.dq)) < 0.53
        )

    def max_sample_gap(self, continuous_imu=False):
        if self.phase != "jump":
            # A disarmed squat never proceeds into the push. After a long
            # pause, only allow the existing stopped re-localization sequence.
            if (
                self.phase == "release"
                and self.policy.ready
                and self.policy.push is None
                and 0 <= self.frame <= 65
                and self.imu.ready
                and self.imu.rotation.as_matrix()[2, 2] > 0.97
                and np.linalg.norm(self.imu.gyro) < 0.5
            ):
                return 1.50
            return 0.80
        j = self.policy.j
        # A committed impulse has a time-indexed continuation in the gait
        # node. Never cross the launch trigger using a predicted posture.
        if self.preview_sent and self.policy.push is not None and j >= 0:
            return SAMPLE_LIMIT
        # Motion holds one unchanged target after its elbow calibration.
        # Do not skip a changing target, the takeoff threshold, or a missing
        # IMU sample. Recheck the current pitch before permitting the gap.
        if (
            continuous_imu
            and self.policy.push is None
            and 76 <= self.frame <= 86
            and len(self.policy.errors) >= 2
            and len(self.policy.elbow_errors) >= 2
        ):
            pitch = math.asin(-self.imu.rotation.as_matrix()[2, 0]) + np.mean(self.policy.errors)
            lead = 0.024 * abs(float(self.policy.anticipate) * self.imu.gyro[1])
            if pitch + lead < self.policy.threshold - 0.02:
                return min(0.145, (90 - self.frame) * 0.02 + 0.004)
        # Once airborne, extra time requires the completed 360 ms estimator.
        # Never skip across the impact phase.
        if continuous_imu and self.policy.adjust is not None:
            if 18 <= j <= 24:
                return 0.125
            if (
                j >= 40
                and self.imu.rotation.as_matrix()[2, 2] > 0.94
                and np.linalg.norm(self.imu.gyro) < 1.2
            ):
                # Preserve a margin below the gait relay's 170 ms release.
                return 0.145
        settled = (
            j >= 62
            and self.imu.rotation.as_matrix()[2, 2] > 0.93
            and np.linalg.norm(self.imu.gyro) < 0.7
        )
        return 0.125 if settled else 0.065

    def resting_after_rise(self):
        """Only use gravity again once the landing motion is over and still."""
        return (
            self.phase == "jump"
            and self.policy.j >= self.policy.wait + 74
            and self.imu.rotation.as_matrix()[2, 2] > 0.96
            and np.linalg.norm(self.imu.gyro) < 0.20
            and np.max(abs(self.q[[3, 9]] - DEFAULT_POS[[3, 9]])) < 0.10
            and np.max(abs(self.dq)) < 0.45
        )

    def release_after_gap(self):
        """The gait may take over before the lean or at the end of the rise.

        Between those two windows we cannot infer a safe posture from a gap.
        In both windows we still need fresh IMU, joint and wall observations.
        """
        if self.phase != "jump":
            return False
        crouching = (
            self.policy.push is None
            and self.policy.j < 0
            and 0 <= self.frame <= 65
            and self.imu.rotation.as_matrix()[2, 2] > 0.93
            and np.linalg.norm(self.imu.gyro) < 0.80
        )
        upright = (
            self.policy.j >= 114
            and self.imu.rotation.as_matrix()[2, 2] >= 0.985
            and np.linalg.norm(self.imu.gyro) < 0.5
            and np.max(abs(self.q[[3, 9]])) < 0.75
            and np.max(abs(self.dq)) < 2.25
        )
        if not (crouching or upright):
            return False
        self.phase = "release"
        self.policy.ready = True
        return True


def steer(pose, goal, turn, inside):
    """Track a world-frame target using the local G1 velocity policy."""
    x, y, yaw = pose
    dx, dy = goal[0] - x, goal[1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    err = wrap(turn - yaw)
    ux = float(np.clip(1.75 * dx, -0.55, 0.55))
    uy = float(np.clip(1.7 * dy, -0.56, 0.25))
    if inside:
        # The near side of a connector can be narrow after a rotated landing.
        if abs(dx) > 0.21 or abs(err) > 0.43:
            uy = max(uy, -0.12)
        elif abs(dx) > 0.14:
            uy = max(uy, -0.27)
    if abs(dx) < 0.026:
        ux = 0.0
    if abs(dy) < 0.025:
        uy = 0.0
    mag = math.hypot(ux, uy)
    if 0.0 < mag < 0.14:
        ux, uy = 0.14 * ux / mag, 0.14 * uy / mag
    u = float(np.clip(c * ux + s * uy, -0.30, 0.57))
    v = float(np.clip(c * uy - s * ux, -0.23, 0.23))
    w = 0.0 if abs(err) < 0.034 else math.copysign(min(0.66, max(0.15, 1.72 * abs(err))), err)
    return u, v, w


class Crossing(Player):
    def __init__(self, node, route="adaptive", *, isolated=False):
        self.node = node
        self.d = JumpDriver()
        self.approach = None
        self.layout = Layout()
        self.anchor = self.pose = self.level = None
        self.reading = self.scanned = -np.inf
        self.restarting = -np.inf
        self.program = self.run_course()
        self.bind(node, lidar=True, isolated=isolated)

    def receiving_scan(self):
        return self.d.phase in ("walk", "settle")

    def resume_walk(self, gap):
        """After a pause, use the last heading only to seed a new wall fit."""
        self.node.log(f"[cliff] walk observation gap={gap:.3f}s, reacquiring walls")
        self.restarting = self.last
        self.reading = -np.inf
        self.latest_scan = None
        self.history.clear()
        if self.pose is not None:
            self.d.imu.correct_yaw(self.pose[2] - np.pi)
        # The common gait clears pending gains on prolonged IMU loss.
        # Announcing gains does not hand control to the jump policy.
        if self.d.n < 3:
            self.publish_gains()

    def wall_seed(self, t):
        """Use the independent localizer only to seed a new two-wall fit."""
        data = self.node._localization
        if (
            self.d.phase != "walk"
            or self.anchor is None
            or not isinstance(data, dict)
            or not data.get("ready")
            or data.get("fit_m") is None
            or not 0.0 <= data["fit_m"] < 0.10
            or not -0.03 <= t - data.get("scan_time", -np.inf) <= 0.22
            or time.monotonic() - self.node._localization_wall > 0.38
        ):
            return None
        pose = np.asarray(data.get("pose"), float)
        rp = np.asarray(data.get("attitude_rp"), float)
        if (
            pose.shape != (3,)
            or not np.isfinite(pose).all()
            or rp.shape != (2,)
            or not np.linalg.norm(rp) < 0.26
            or np.linalg.norm(pose[:2] - self.anchor[:2]) > 0.55
        ):
            return None
        return pose, Rotation.from_euler("xyz", [*rp, pose[2]])

    def register(self, points, q, rotation, seed):
        match = fit(points, q, rotation, seed)
        if match is None:
            return None
        pose, level, stats = match
        if (
            not np.isfinite(pose).all()
            or not 0.0 <= stats[0] <= 0.006
            or not 0.0 <= stats[3] <= 0.40
            or not 11.4 < pose[0] < 13.92
            or not 10.72 < pose[1] < 20.84
            or np.linalg.norm(pose[:2] - self.anchor[:2]) > 0.60
        ):
            return None
        return pose, level

    def locate(self):
        """The scan and waist encoders must refer to the same instant."""
        scan = self.latest_scan
        if scan is None or not self.history:
            return
        t = stamp(scan)
        if t <= self.scanned or not 0 <= self.last - t <= 0.2:
            return
        ti, q, r = min(self.history, key=lambda sample: abs(sample[0] - t))
        if abs(t - ti) > 0.015:
            return
        self.scanned = t
        if self.anchor is None:
            self.anchor = self.node.position()
            if self.anchor is None:
                return
        try:
            points = cloud_xyz(scan)
            if not 250 <= len(points) <= 65536:
                return
            rotation = Rotation.from_euler("z", np.pi) * r
            match = self.register(points, q, rotation, self.anchor)
            if match is None and self.last - self.reading > 0.35:
                candidate = self.wall_seed(t)
                if candidate is not None:
                    seed, attitude = candidate
                    match = self.register(points, q, attitude, seed)
                    if match is not None:
                        pose, level = match
                        if (
                            np.linalg.norm(pose[:2] - seed[:2]) > 0.22
                            or abs(wrap(pose[2] - seed[2])) > 0.16
                        ):
                            return
                        # Keep the gyro increment between this scan and now.
                        delta = wrap(pose[2] - rotation.as_euler("xyz")[2])
                        self.d.imu.rotation = Rotation.from_euler("z", delta) * self.d.imu.rotation
                        self.node.log("[cliff] recovered wall heading from a fresh scan")
            if match is None:
                return
            pose, level = match
            self.anchor = self.pose = pose
            self.level, self.reading = level, t
            if self.layout.lips is None and pose[0] < 12.78:
                land = self.layout.add(floor(points, q, pose, level)[:, 1])
                if land is not None:
                    self.node.log(f"[cliff] LiDAR lips={land.tolist()}")
        except (ValueError, TypeError, IndexError, BufferError, np.linalg.LinAlgError):
            return

    def walk_to(self, goal, yaw, stage, timeout=17.0):
        d = self.d
        d.phase, d.frame = "walk", -1
        start = self.last
        stopped = None
        last_log = -np.inf
        quiet = 0
        corrections = 0
        heading_checked = False
        entry = stage == "entry"
        jump = entry or stage == "connector"
        exit_zone = stage == "exit"
        while self.last - start < timeout:
            self.locate()
            if self.last - self.reading > 0.24:
                quiet = 0
                stopped = None
                if self.last - max(start, self.reading, self.restarting) > 1.8:
                    raise RuntimeError(f"{stage}: no reliable wall fit")
                yield "walk", ZERO
                continue
            pose = self.pose
            x, y, a = pose
            target, heading = goal, yaw
            if entry and x > 12.86:
                target, heading = (12.39, 20.125), -math.pi
            dx, dy, da = abs(goal[0] - x), abs(goal[1] - y), abs(wrap(yaw - a))
            # Avoid hunting around the same setpoint after repeated braking.
            # The final edge and heading checks still apply before takeoff.
            aligning = self.last - start > 7.0
            if self.last - last_log >= 1.0:
                self.node.log(f"[cliff] {stage} n={d.n} scan={pose.round(3).tolist()} goal={goal}")
                last_log = self.last
            if stopped is None:
                close = (
                    dx < 0.060 and -0.042 < y - goal[1] < 0.071 and da < 0.061
                    if aligning
                    else dx < 0.044 and dy < 0.042 and da < 0.050
                )
                if (exit_zone and dx < 0.14 and dy < 0.12 and da < 0.15) or close:
                    stopped = self.last
                    quiet = 0
                else:
                    yield "walk", steer(pose, target, heading, stage == "connector")
                    continue
            stable = d.loaded() if jump else d.gate()
            if d.walk_ticks != 1:
                quiet = 0
            quiet = quiet + 1 if stable else 0
            # A long IMU interruption resets the gait node, including gains
            # registered at mission start. Re-arm before each quiet launch.
            if jump and quiet == 2:
                self.publish_gains()
            if self.last - stopped > 0.74 and quiet >= 5 and self.last - self.reading < 0.115:
                edge_tolerance = 0.058 if aligning else 0.047
                if (exit_zone and dx < 0.20 and dy < 0.16 and da < 0.19) or (
                    dx < 0.096 and dy < (edge_tolerance if jump else 0.083) and da < 0.080
                ):
                    if jump and self.layout.lips is None:
                        yield "walk", ZERO
                        continue
                    if (jump and d.n == 2 and not heading_checked and wide_final_gap(self.layout.lips)
                            and da > math.radians(3.) and self.last - start < timeout - 3.):
                        # A small yaw error grows into lateral motion over a long
                        # jump. Turn once on the platform, then brake and check
                        # both feet and the wall fit again before loading.
                        heading_checked = True
                        sign = math.copysign(1., wrap(yaw - a))
                        until = self.last + .18
                        self.node.log(f"[cliff] trim heading before jump 3 error={math.degrees(da):.2f}")
                        while (self.last < until - .001 and 0. <= self.last - self.reading < .17
                               and d.walk_ticks == 1 and math.hypot(self.pose[0]-x, self.pose[1]-y) < .04
                               and sign * wrap(yaw-self.pose[2]) > .025):
                            yield "walk", (0., 0., sign * .19)
                            self.locate()
                        stopped = None
                        quiet = 0
                        yield "walk", ZERO
                        continue
                    if jump and corrections < 2 and self.last - start < 12.0 and uneven_stance(d.q):
                        # Half a gait cycle, away from the lip and towards the
                        # centre line. Reacquire position and stability after it.
                        corrections += 1
                        self.node.log(f"[cliff] realign before jump {d.n + 1} step={corrections}")
                        until = self.last + 0.30
                        step = (-0.11, 0.11 if goal[0] > x else -0.11, 0.0)
                        while self.last < until - 0.001 and self.last - self.reading < 0.24:
                            yield "walk", step
                            self.locate()
                        stopped = None
                        quiet = 0
                        continue
                    self.settle_time = self.last - stopped
                    return
                stopped = None
            yield "walk", ZERO
        raise RuntimeError(f"{stage}: alignment timeout")

    def launch(self):
        d = self.d
        motion = d.policy
        if not d.loaded():
            raise RuntimeError("entry rejected")
        self.publish_gains()
        x, y, a = self.pose
        d.n += 1
        self.node.log(
            f"[cliff] takeoff {d.n} wait={self.settle_time:.3f}s pose={tuple(map(float, self.pose))}"
        )
        # Reset accumulated yaw/tilt drift with a stationary LiDAR fit.
        d.imu.rotation = Rotation.from_euler("z", -np.pi) * self.level
        motion.reset()
        d.preview_sent = False
        d.phase = "jump"
        while not motion.ready:
            if motion.landing_gap or motion.recover_pitch:
                # Impact timing can differ from the predicted rotation. At
                # the bottom of the squat both feet briefly lie flat again.
                tick = round((self.last - motion.start) * 50) - motion.push
                impact = motion.landing_gap and 39 <= tick <= 45
                settled = motion.recover_pitch and tick > 45 and np.linalg.norm(d.imu.gyro) < 1.2
                if settled or (impact and np.linalg.norm(d.imu.gyro) < 2.4):
                    legs = -d.q[:12].reshape(2, 6)[:, [0, 3, 4]].sum(axis=1)
                    pitch = -math.asin(d.imu.rotation.as_matrix()[2, 0])
                    if abs(legs[0] - legs[1]) < .08 and abs(pitch) < .45:
                        delta = np.clip(legs.mean() - pitch - motion.bias, -.16, .16)
                        d.imu.rotation *= Rotation.from_rotvec([0., delta if settled else .45 * delta, 0.])
                        if settled:
                            motion.orientation = None
                            motion.rate = d.imu.gyro[:2].copy()
                motion.recover_pitch = False
            cmd = motion.command(self.last, d.q, d.dq, d.imu.gyro, d.imu.rotation.as_matrix()[2])
            d.frame = motion.frame
            # Only command() can finish a normal landing here. A gap that
            # disarms the jump between callbacks exits the loop without a marker.
            yield ("settled" if motion.ready else "joint"), cmd
        interrupted = d.phase == "release" and motion.j < 0
        if interrupted:
            self.node.log(f"[cliff] sensor gap before push n={d.n}, checking stance at launch point")
            d.n -= 1
        elif d.phase == "release":
            self.node.log(f"[cliff] sensor gap late in rise n={d.n}, checking stance and landing")
        else:
            self.node.log(
                f"[cliff] recovered n={d.n} push={motion.push} peak={motion.peak:.3f} "
                f"estimated_delay_ms={motion.delay_ms:.1f} retimed={int(motion.retimed)} "
                f"heel={motion.peak_heel:.3f}"
            )
        d.phase, d.frame = "release", -1
        for _ in range(10):
            yield "idle", None
        d.phase = "settle"
        # Reacquire the walls before driving. This rough search seed never
        # substitutes for a scan and never starts another jump.
        self.anchor = (x, y if interrupted else y - 1.45, a)
        self.latest_scan = None
        self.reading = -np.inf
        self.history.clear()
        quiet = 0
        for _ in range(128):
            yield "walk", ZERO
            self.locate()
            quiet = quiet + 1 if d.gate() and d.walk_ticks == 1 else 0
            if quiet >= 18 and self.last - self.reading < 0.17:
                if interrupted:
                    if abs(x - self.pose[0]) > 0.25 or not -0.13 < self.pose[1] - y < 0.37:
                        raise RuntimeError("could not confirm launch platform")
                    self.publish_gains()
                    return False
                if y - self.pose[1] < 0.84:
                    raise RuntimeError("could not confirm landing")
                self.node.log(f"[cliff] landed {d.n} scan={self.pose.round(3).tolist()}")
                return True
        raise RuntimeError("unstable walk handoff")

    def cross_gap(self, goal, stage):
        # At most one fresh alignment after an interrupted squat. A push,
        # flight, failed landing or official respawn never enters this branch.
        for _ in range(2):
            yield from self.walk_to(goal, SOUTH, stage)
            if (yield from self.launch()):
                return
        raise RuntimeError("repeated interruptions before push")

    def run_course(self):
        # The entrance platform has fixed dimensions. Even here walk_to()
        # waits for a LiDAR consensus before authorizing the first push.
        yield from self.cross_gap(launch_goal(FLOOR_NORTH - LANDING), "entry")
        for lip in self.layout.lips[1:]:
            yield from self.cross_gap(launch_goal(lip), "connector")
        yield from self.walk_to((12.49, 11.375), 0.0, "turn")
        yield from self.walk_to((13.55, 11.375), 0.0, "exit")
        self.node.log(f"[cliff] exit confirmed by LiDAR {self.pose.round(3).tolist()}")
