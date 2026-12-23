"""ROS adapter for the cliff policy. Uses stamped encoder and pelvis IMU messages."""
import json
from collections import deque
import threading
import time
import math
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState, PointCloud2
from custom.geometry import cloud_xyz
from custom import skill_window
from custom.sensor_walk import SKILL_GAINS, SKILL_TARGETS, mark_skill_end, release_skill
from .station import Approach, entry_edge, final_approach, scan_pose
from .driver import Driver, LOCATION
from .handoff import Handoff
from .sensor_balance import SensorDriver
from .targeted import TargetedBalance
from .gravity import GravityDriver
from .launch import LaunchCorrection, LaunchDriver
from .second import SecondCorrection, SecondDriver
from .pitch import CombinedDriver, PitchCorrection
from .third import ThirdCorrection, ThirdDriver
from .clearance import ExitGait, exit_pose
from .stride import StrideGait
from .rebound import Rebound, ReboundDriver
from .contact import Contact, ContactDriver
from .link import LinkWalk, link_pose
from .impact import ImpactCorrection, ImpactDriver


def stamp(msg):
    t = msg.header.stamp
    return t.sec + t.nanosec * 1e-9


def centre_connector(cmd, pose):
    """Track the fixed east connectors beside gaps 2 and 4 in the public map."""
    vx, _, _ = cmd
    x, _, yaw = pose
    # Compensate for the forward command's world-x component after a rotated
    # landing. The jump policy has a small rightward displacement in flight.
    err = -math.radians(84.) - yaw
    sideways = float(np.clip(1.35*(12.36-x), -.17, .22))
    vy = (sideways - vx*math.cos(yaw)) / max(.65, -math.sin(yaw))
    return [vx, float(np.clip(vy, -.23, .26)), float(np.clip(1.4*err, -.36, .36))]


class Player:
    # Align each launch to a repeatable phase within the 10 Hz scan cycle.
    START_PHASE = 3
    DEFAULT_HYBRID = 'hybrid_stride'
    SECOND_JUMP_FEEDBACK = False

    def __init__(self, node, route):
        if route == 'hybrid':
            route = self.DEFAULT_HYBRID
        # The single-correction options share the same measured link and exit gait.
        motion = route
        if route in ('hybrid_handover', 'hybrid_touchdown', 'hybrid_contact', 'hybrid_contact_late'):
            route = 'hybrid_rebound'
        if route not in ('five', 'hybrid_base', 'hybrid_launch', 'hybrid_impact', 'hybrid_pitch',
                         'hybrid_third', 'hybrid_exit', 'hybrid_stride', 'hybrid_link', 'hybrid_rebound'):
            raise ValueError('Unknown cliff route')
        self.node = node
        self.link = LinkWalk(LOCATION/'link.json') if route in ('hybrid_link', 'hybrid_rebound') else None
        if route in ('hybrid_stride', 'hybrid_link', 'hybrid_rebound'):
            self.exit_gait = StrideGait(LOCATION/'stride.json')
        else:
            self.exit_gait = ExitGait(LOCATION/'clearance.json') if route == 'hybrid_exit' else None
        handoff = Handoff.load(LOCATION/'handoff.npz') if route != 'five' else None
        if handoff is None:
            self.d = Driver(delayed=True)
        else:
            balance = TargetedBalance.load(LOCATION/'sensor_balance.npz')
            if route == 'hybrid_impact':
                correction = ImpactCorrection(LOCATION/'impact.npz')
                self.d = ImpactDriver(delayed=True, handoff=handoff, balance=balance,
                                      correction=correction)
            elif route == 'hybrid_base':
                self.d = GravityDriver(delayed=True, handoff=handoff, balance=balance)
            else:
                launch = LaunchCorrection.load(LOCATION/'launch.npz')
                if route in ('hybrid_pitch', 'hybrid_third', 'hybrid_exit', 'hybrid_stride', 'hybrid_link', 'hybrid_rebound'):
                    driver = CombinedDriver if route == 'hybrid_pitch' else ThirdDriver
                    extra = {'third': ThirdCorrection.load(LOCATION/'third.npz')} if driver is ThirdDriver else {}
                    if route == 'hybrid_rebound':
                        driver = ReboundDriver
                        extra['correct_step'] = motion != 'hybrid_touchdown'
                        extra['correct_landing'] = motion not in ('hybrid_handover', 'hybrid_contact', 'hybrid_contact_late')
                        if motion in ('hybrid_contact', 'hybrid_contact_late'):
                            driver = ContactDriver
                            extra['allow_early'] = motion == 'hybrid_contact'
                            extra['contact'] = Contact.load(LOCATION/'contact.npz')
                        extra['rebound'] = Rebound.load(LOCATION/'rebound.npz')
                    self.d = driver(delayed=True, handoff=handoff, balance=balance, launch=launch,
                                    second=SecondCorrection.load(LOCATION/'second.npz'),
                                    pitch=PitchCorrection.load(LOCATION/'pitch.npz'), **extra)
                elif self.SECOND_JUMP_FEEDBACK:
                    self.d = SecondDriver(delayed=True, handoff=handoff, balance=balance, launch=launch,
                                          second=SecondCorrection.load(LOCATION/'second.npz'))
                else:
                    self.d = LaunchDriver(delayed=True, handoff=handoff, balance=balance,
                                          launch=launch)
        filename = 'hybrid_fast.json' if handoff else 'five.json'
        program = json.loads((LOCATION / filename).read_text())
        self.program = self.synchronized(program)
        self.approach = Approach() if handoff else None
        self.bind(node, lidar=self.approach is not None)

    def bind(self, node, *, lidar, isolated=False):
        """Connect a cliff motion to the common sensor gait and stamped ROS streams."""
        self.respawns = node.respawns
        self.done = threading.Event()
        self.error = None
        self.enabled = False
        self.start = self.last = self.indices = self.pending = None
        self.imu_since = None
        self.targets = node.create_publisher(JointState, SKILL_TARGETS, 10)
        self.gains = node.create_publisher(JointState, SKILL_GAINS, 10)
        self.trajectories = None
        if hasattr(self.d.policy, 'preview'):
            self.trajectories = node.create_publisher(skill_window.JointTrajectory, skill_window.TOPIC, 1)
        self.history = deque(maxlen=14)
        self.latest_scan = None
        self.landing_edge = None
        self.link_seen = set()
        # Serialize IMU, encoder and LiDAR callbacks on the mission thread.
        # The runner keeps receiving status and respawn events independently.
        self.sensor_executor = None
        self.sensor_node = node
        if isolated:
            from rclpy.node import Node
            from rclpy.executors import SingleThreadedExecutor
            self.sensor_node = Node('team16_cliff_sensors', context=node.context,
                                    use_global_arguments=False, enable_rosout=False,
                                    start_parameter_services=False)
            self.sensor_executor = SingleThreadedExecutor(context=node.context)
            self.sensor_executor.add_node(self.sensor_node)
        port = self.sensor_node
        self.subs = [port.create_subscription(Imu, '/imu', self.imu, qos_profile_sensor_data),
                     port.create_subscription(JointState, '/joint_states', self.joints, 10)]

        if lidar:
            self.subs.append(port.create_subscription(PointCloud2, '/lidar/points',
                                                      self.store_scan, qos_profile_sensor_data))

    def receiving_scan(self):
        return ((self.d.n in (0, 1) and self.d.phase == 'walk') or
                (self.d.n == 2 and self.d.phase == 'settle') or
                (self.exit_gait is not None and self.d.n == 3 and self.d.phase == 'settle'))

    def store_scan(self, msg):
        if self.receiving_scan():
            self.latest_scan = msg

    def approach_command(self, segment, start):
        if isinstance(self.d, SecondDriver):
            self.d.second.reset()
        scan = self.latest_scan
        if scan is None or not self.history:
            return segment
        t = stamp(scan)
        if not 0. <= self.last - t <= .18:
            return segment
        ti, q, rotation = min(self.history, key=lambda row: abs(row[0]-t))
        if abs(ti-t) > .015:
            return segment
        try:
            pose = scan_pose(cloud_xyz(scan), q, rotation, t-start, self.landing_edge)
            adjusted = self.approach.decide(pose, t-start, segment)
            if isinstance(self.d, SecondDriver):
                self.d.second.approach(pose, t-start, adjusted, self.approach.coef)
        except (ValueError, TypeError, BufferError, IndexError, np.linalg.LinAlgError):
            return segment
        if pose is not None:
            self.node.log(f'[approach] t={t-start:.3f} pose={pose.round(4).tolist()} command={adjusted}')
        return adjusted

    def wall_pose(self, estimator, stride=4):
        scan = self.latest_scan
        pose = None
        if scan is not None and self.history:
            try:
                if (scan.width <= 0 or scan.height <= 0 or scan.point_step < 12
                        or scan.row_step < scan.width * scan.point_step
                        or len(scan.data) < scan.height * scan.row_step):
                    return None
                t = stamp(scan)
                ti, q, rotation = min(self.history, key=lambda row: abs(row[0]-t))
                if 0. <= self.last-t <= .18 and abs(ti-t) <= .015:
                    pose = estimator(cloud_xyz(scan)[::stride], q, rotation)
            except (ValueError, TypeError, BufferError, IndexError, np.linalg.LinAlgError):
                pose = None
        return pose

    def link_command(self):
        pose = self.wall_pose(link_pose)
        rotation = self.d.imu.rotation
        score = self.link.predict(pose, rotation)
        commands = self.link.segments(pose, rotation)
        measured = pose.tolist() if pose is not None else None
        self.node.log(f'[link] pose={measured} projected={score} active={len(commands) > 1} '
                      f'first={commands[0]}')
        return commands

    def exit_command(self):
        pose = self.wall_pose(exit_pose)
        index = self.exit_gait.index(pose)
        measured = pose.tolist() if pose is not None else None
        self.node.log(f'[exit_gait] action={index} pose={measured}')
        commands = self.exit_gait.route(pose)
        if isinstance(self.exit_gait, StrideGait):
            self.node.log(f'[exit_stride] frames={commands[1][0]}')
        return commands

    def wait_for_takeoff(self):
        """Require an uninterrupted settled stance on the trained encoder phase."""
        start = self.last
        quiet = 0
        previous = None
        while self.last-start < 1.2:
            if previous is not None and not .012 <= self.last-previous <= .028:
                quiet = 0
            previous = self.last
            quiet = quiet+1 if self.d.gate() else 0
            if quiet >= 3 and round(self.last*50) % 5 == self.START_PHASE:
                self.node.log(f'[cliff] takeoff {self.d.n+1} wait={self.last-start:.3f}s '
                              f'pose={self.node.position()}')
                return
            yield 'walk', [0., 0., 0.]
        raise RuntimeError('no stable takeoff stance')

    def synchronized(self, program):
        # Start on the same 50 Hz encoder phase for every takeoff.
        for i, segment in enumerate(program):
            if segment == 'jump':
                if self.approach is not None and self.d.n == 0:
                    self.landing_edge = self.wall_pose(entry_edge, stride=1)
                    self.node.log(f'[cliff] LiDAR landing edge={self.landing_edge}')
                yield from self.wait_for_takeoff()
                if self.link is not None and self.d.n == 2:
                    qerr, aerr = self.d.policy.entry_errors(self.d.q, self.d.imu.rotation)
                    self.node.log(f'[link_gate] qerr={qerr:.6f} tilt={aerr:.6f} '
                                  f'gyro={np.linalg.norm(self.d.imu.gyro):.6f} '
                                  f'dq={np.max(abs(self.d.dq)):.6f}')
            if (self.link is not None and self.d.n == 2 and i > 0 and program[i-1] == 'jump'):
                yield from self.d.commands(self.link_command())
                continue
            if (self.approach is not None and self.d.n == 2 and i > 0 and program[i-1] == 'jump'):
                pose = self.wall_pose(link_pose)
                segment = final_approach(segment, pose)
                self.node.log(f'[cliff] final approach pose={pose} frames={segment[0]}')
            if (self.exit_gait is not None and self.d.n == 3 and i > 0 and program[i-1] == 'jump'):
                yield from self.d.commands(self.exit_command())
                return
            if (self.approach is not None and self.d.n == 1 and
                    i > 0 and program[i-1] == 'jump' and segment != 'jump'):
                start = self.last
                yield from self.d.commands([[70, *segment[1:]]])
                segment = self.approach_command([segment[0]-70, *segment[1:]], start)
            yield from self.d.commands([segment])

    def fail(self, reason):
        self.error = str(reason)
        self.done.set()

    def imu(self, msg):
        if self.done.is_set():
            return
        a, g = msg.linear_acceleration, msg.angular_velocity
        try:
            timed = hasattr(self.d, 'max_sample_gap')
            now = stamp(msg)
            previous = self.d.imu.stamp
            if previous is None or not 0. <= now-previous <= .025:
                self.imu_since = now
            restoring = timed and self.d.phase == 'release' and not self.d.imu.ready
            resting = timed and self.d.resting_after_rise()
            bridging = getattr(self.d, 'preview_sent', False)
            if bridging and previous is not None and .025 < now - previous <= skill_window.SAMPLE_LIMIT:
                rates = self.d.policy.missing_rates(previous, now)
                self.d.imu.bridge_rotation(rates)
            self.d.imu.update(now, [g.x, g.y, g.z], [a.x, a.y, a.z],
                              correct_gravity=restoring or resting or self.d.phase not in ('jump', 'release'),
                              bridge_limit=skill_window.SAMPLE_LIMIT if bridging else None)
            if timed and self.d.phase == 'jump' and not self.d.imu.ready:
                if not self.d.release_after_gap():
                    self.fail('IMU timeout during jump')
                return
            self.advance()
        except Exception as exc:
            self.fail(exc)

    def joints(self, msg):
        if self.done.is_set():
            return
        try:
            if self.indices is None:
                self.indices = [msg.name.index(name) for name in self.d.policy.names]
            self.pending = msg
            self.advance()
        except Exception as exc:
            self.fail(exc)

    def advance(self):
        d = self.d
        if not self.enabled or self.pending is None or not d.imu.ready:
            return
        t = stamp(self.pending)
        if d.imu.stamp < t - .003:
            return
        if self.node.respawns != self.respawns:
            self.fail('respawn')
            return
        walking = d.phase in ('walk', 'release', 'settle')
        # The legacy clip counts callbacks. The new jump uses sensor time,
        # so it can also skip a delayed packet while landing or standing up.
        early = (d.phase == 'jump' and 0 <= d.frame < 60
                 and d.imu.rotation.as_matrix()[2, 2] > .97 and np.linalg.norm(d.imu.gyro) < 1.)
        limit = .10 if walking else .065 if early else .045
        timed = hasattr(d, 'max_sample_gap')
        if timed:
            continuous = (self.imu_since is not None and self.last is not None
                          and self.imu_since <= self.last + .003)
            limit = d.max_sample_gap(continuous_imu=continuous)
        may_skip = timed or ((walking or early) and
                             (self.last is None or d.imu.stamp-self.last <= limit))
        if may_skip and ((self.last is not None and t <= self.last) or d.imu.stamp-t > .025):
            # A queued packet says nothing about the gap to the next usable
            # sample. Measure that gap on receipt, before advancing the policy.
            self.pending = None
            return
        if d.imu.stamp - t > .025:
            self.fail('stale joint observation')
            return
        if self.last is not None and t <= self.last:
            self.fail('non-monotonic joint timestamp')
            return
        if self.start is None:
            self.start = t
        dt = t-self.last if self.last is not None else .02
        if timed and not walking and dt > limit and d.release_after_gap():
            walking, limit = True, d.max_sample_gap()
        if dt > limit:
            self.fail(f'encoder timeout ({dt:.3f}s during {d.phase})')
            return
        if timed and not walking and dt > .065:
            self.node.log(f'[cliff] encoder gap={dt:.3f}s n={d.n} j={d.policy.j} imu_continuous={continuous}')
        d.walk_ticks = max(1, round(dt*50)) if walking else 1
        self.last = t
        d.q = np.asarray(self.pending.position)[self.indices]
        d.dq = np.asarray(self.pending.velocity)[self.indices]
        if not (np.isfinite(d.q).all() and np.isfinite(d.dq).all()):
            self.fail('non-finite encoders')
            return
        self.pending = None
        if timed and walking and dt > .10:
            self.resume_walk(dt)
        if self.receiving_scan():
            self.history.append((t, d.q, d.imu.rotation))
        old = d.phase
        try:
            mode, cmd = next(self.program)
        except StopIteration:
            self.done.set()
            return
        if mode == 'walk':
            if (d.phase == 'walk' and d.n in (1, 2) and self.approach is not None
                    and cmd[0] > .1):
                pose = self.node.position()
                data = self.node._localization or {}
                if (pose is not None and 11.72 < pose[0] < 12.78
                        and -2.08 < pose[2] < -1.03 and 12.9 < pose[1] < 19.35
                        and -.02 <= t-data.get('scan_time', -np.inf) <= .25
                        and data.get('fit_m') is not None and data['fit_m'] < .10):
                    cmd = centre_connector(cmd, pose)
                    if d.n not in self.link_seen:
                        self.link_seen.add(d.n)
                        self.node.log(f'[cliff] connector {d.n} pose={pose}')
            self.node.cmd_vel(*cmd)
        elif (mode == 'joint' and self.trajectories is not None and d.policy.j >= 0
              and self.trajectories.get_subscription_count()):
            future = d.policy.preview(skill_window.STEPS)
            self.trajectories.publish(skill_window.trajectory(t, cmd, future))
            d.preview_sent = True
        elif mode in ('joint', 'settled'):
            d.preview_sent = False
            target = JointState(name=d.policy.names, position=cmd.tolist())
            if mode == 'settled':
                mark_skill_end(target, t)
            self.targets.publish(target)
        if isinstance(d, ContactDriver) and d.n == 2 and d.frame in (145, 154, 180):
            self.node.log(f'[contact] k={d.frame} choice={d.second_landing.choice} '
                          f'peak_rad={d.second_landing.peak:.6f} scores={d.second_landing.scores}')
        if isinstance(d, ReboundDriver):
            if d.correct_step and d.n == 2 and d.frame == 198:
                self.node.log(f'[handover] value={d.rebound.signal:.6f} active={int(d.rebound.active)}')
            if d.correct_landing and d.n == 3 and d.frame in (140, 152):
                self.node.log(f'[landing] k={d.frame} choice={d.rebound.choice} scores={d.rebound.scores}')
        if isinstance(d, ThirdDriver) and d.n == 3 and d.frame in (117, 148, 180):
            self.node.log(f'[third] k={d.frame} peak_rad={d.third.peak:.6f}')
        if isinstance(d, CombinedDriver) and d.n == 2 and d.frame in (158, 180, 217):
            self.node.log(f'[pitch] k={d.frame} enabled={d.pitch.enabled} corrected={d.pitch.count}')
        if isinstance(d, SecondDriver) and d.n == 2 and d.frame == 0:
            self.node.log(f'[second_stance] narrow={d.second.narrow}')
            self.node.log(f'[second] distance={d.second.distance} stance={d.second.context}')
        if isinstance(d, ImpactDriver) and d.n in (2, 3) and d.frame == 140:
            self.node.log(f'[impact] jump={d.n} score={d.correction.score:.4f} '
                          f'action={d.correction.selected}')
        if isinstance(d, GravityDriver) and d.frame == 0:
            self.node.log(f'[gravity] jump={d.n} correction_deg={np.round(d.offsets[-1],4).tolist()}')
        if isinstance(d, SensorDriver) and d.frame == d.balance.frames[-1]:
            self.node.log(f'[balance] jump={d.n} risk={d.balance.risk:.4f}')
        if d.phase != old or d.frame in (110, 117, 133, 148, 158, 180, 210, 230, 330):
            self.node.log(f'[cliff] stamp={t:.3f} t={t-self.start:.3f} {d.phase} n={d.n} '
                          f'k={d.frame} arms={np.rad2deg(d.q[[16,23]]).round(1)} '
                          f'rpy={d.imu.rotation.as_euler("xyz", degrees=True).round(1)} g={d.imu.gyro.round(2)}')

    def publish_gains(self):
        policy = self.d.policy
        self.gains.publish(JointState(name=policy.names, position=policy.kp.tolist(),
                                       velocity=policy.kd.tolist()))

    def handoff_after_error(self):
        """A dropped packet during flight can precede a delayed fall event."""
        self.enabled = False
        d = self.d
        in_jump = (d.phase == 'jump' and getattr(d.policy, 'push', None) is not None)
        if self.error != 'tilt' and not in_jump and self.node.respawns == self.respawns:
            return
        end = time.monotonic()+20.
        first = previous = None
        while self.node.respawns == self.respawns and time.monotonic() < end:
            self.node.stop()
            # During an interrupted jump, give the gait time to take over.
            # A new, sustained upright estimate may clear the handoff early.
            if in_jump and self.error != 'tilt':
                data = self.node._localization or {}
                t = data.get('scan_time')
                now = time.monotonic()
                if (t is not None and data.get('ready') and t > (self.last or 0.) + .90
                        and now-self.node._localization_wall < .38
                        and self.node._gait_seen is not None and now-self.node._gait_seen < .4
                        and np.linalg.norm(data.get('attitude_rp', [np.inf])) < .15):
                    if first is None or not 0. <= t-previous <= .25:
                        first = t
                    previous = t
                    if t-first >= .39:
                        return
                else:
                    first = previous = None
            time.sleep(.05)
        if self.node.respawns != self.respawns:
            ready = self.node.wait_for_restart(time.monotonic()+10.)
            self.node.log(f'[cliff] stable sensors after respawn={ready}')

    def listen(self, duration):
        """Use the waiting mission thread to dispatch just the cliff sensors."""
        if self.sensor_executor is None:
            return self.done.wait(duration)
        end = time.monotonic() + duration
        while not self.done.is_set():
            remaining = end-time.monotonic()
            if remaining <= 0.:
                return False
            self.sensor_executor.spin_once(timeout_sec=min(.10, remaining))
        return True

    def play(self):
        try:
            self.node.stop()
            deadline = time.monotonic() + 6.
            while not (self.indices and self.d.imu.ready and
                       self.gains.get_subscription_count() and self.targets.get_subscription_count()):
                if time.monotonic() > deadline or self.error:
                    return self.node.fail(self.error or 'cliff sensor/actuator unavailable')
                self.listen(.02)
            self.publish_gains()
            self.listen(.6)
            self.enabled = True
            if not self.listen(130.):
                self.fail('cliff policy timed out')
            if self.error:
                t = (self.last or 0.) - (self.start or 0.)
                self.handoff_after_error()
                return self.node.fail(f'{self.error} at t={t:.3f} n={self.d.n} frame={self.d.frame}')
            return self.node.result(jumps=self.d.n, elapsed_s=self.last-self.start)
        finally:
            self.done.set()
            self.node.stop()
            release_skill(self.gains)
            if self.sensor_executor is not None:
                self.sensor_executor.remove_node(self.sensor_node)
                self.sensor_executor.shutdown()
                self.sensor_node.destroy_node()
            else:
                for sub in self.subs:
                    self.node.destroy_subscription(sub)
            for pub in (self.targets, self.gains):
                self.node.destroy_publisher(pub)
            if self.trajectories is not None:
                self.node.destroy_publisher(self.trajectories)
