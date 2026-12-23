"""Door-first observation and a single left-foot strike, driven by public ROS data."""
import math
import time

import numpy as np

from custom.geometry import mapped_cloud, rotation2, wrap
from custom.walking import sensor_limit, obstructed
from custom.perception import sensing_retreat_distance
from custom.mission_6 import contact, drive, field_match as field, strike_match as direct
from custom.mission_6.entry_control import (
    BrakeModel, KeeperModel, SupportModel, TimedPolicy, plan_pace, should_stop, update_pace,
)
from custom.mission_6.field_vision import BallModel, aim, lidar_keeper_x
from custom.mission_6.goal_timing import CENTRE
from custom.mission_6.match_policy import approach_pose, body_error, sensors
from custom.mission_6.mission_6 import sim_time, full_ball
from custom.mission_6.strike import Strike
from custom.mission_6.stance import TOPIC as STANCE_TOPIC
from std_msgs.msg import Empty
from custom.mission_6.remote_entry import RemoteEntry


# Centre of the public soccer doorway at x=13 (y=8.35 to 9.85).
DOOR_Y = 9.10
HALLWAY_WAYPOINT = (14.05, DOOR_Y)
DOOR_VIEW = (12.25, 9.30)


class EntryVision(field.Vision):
    # RGB and depth arrive on separate topics with a common capture timestamp.
    max_rgbd_skew = .002
    poll_interval = .006

    def __init__(self, m):
        super().__init__(m)
        self.model = BallModel(field.HERE/'entry_ball.npz')
        self.keeper = KeeperModel(field.HERE/'entry_keeper.npz')
        self.lidar_history = []

    def _keeper_scan(self, msg):
        points = mapped_cloud(self._buffer, msg)
        return None if points is None else lidar_keeper_x(points)

    def _fit_observations(self, now):
        rgb_fit = self.keeper.fit(self.history, now)
        if rgb_fit is not None:
            return rgb_fit
        if (now is None or len(self.lidar_history) < 7
                or self.lidar_history[-1][0]-self.lidar_history[0][0] < .8
                or not 0 <= now-self.lidar_history[-1][0] <= 15.):
            return None
        return self.keeper.fit(self.lidar_history, now)

    def fit(self, deadline, seconds):
        from sensor_msgs.msg import PointCloud2

        m = self.mission
        end = min(deadline, time.monotonic()+seconds)
        fit = self._fit_observations(sim_time(m))
        if seconds <= 0. or fit is not None:
            return fit
        # The downward camera often sees the ball but not the distant keeper.
        # Keep the ball lock independent and collect LiDAR only while stopped.
        self.lidar_history.clear()
        pending = None
        while time.monotonic() < end:
            m.stop()
            pose, now = m.position(), sim_time(m)
            if (pose is None or now is None or time.monotonic()-m._localization_wall > .38
                    or not sensor_limit(m._localization, time.monotonic()-m._localization_wall)):
                time.sleep(.025)
                continue
            cloud = m.latest('/lidar/points', PointCloud2, timeout=.05)
            # The next scan gives the localization and TF publishers time to catch up.
            if cloud is not None and (pending is None or pending.header.stamp != cloud.header.stamp):
                previous, pending = pending, cloud
                if previous is not None:
                    stamp = previous.header.stamp
                    t = stamp.sec + stamp.nanosec*1e-9
                    if 0 <= now-t <= .45 and (not self.lidar_history or t > self.lidar_history[-1][0]):
                        x = self._keeper_scan(previous)
                        if x is not None:
                            self.lidar_history.append((t, x))
            frame = self.frame(timeout=.07, fresh=True)
            if frame is not None:
                self._transform(frame)
            fit = self._fit_observations(sim_time(m))
            if fit is not None:
                break
        m.log(f'[entry] keeper observations RGB-D={len(self.history)} '
              f'LiDAR={len(self.lidar_history)} fit={fit}')
        return fit


def candidate(item):
    if item is None:
        return False
    x, y = item.xyz[:2]
    if not (7.0 <= x <= 11.5 and 5.25 <= y <= 8.75):
        return False
    if field.usable_view(item):
        return True
    u, v, w, h = item.detection.bbox
    return (v <= 1 and u > 2 and u+w < 638 and w >= 18 and h >= .34*w
            and item.detection.confidence >= .83)


class DoorTrack:
    """A coarse observation may only route the robot to a second, closer view."""
    def __init__(self):
        self.history = []

    def observe(self, item, stamp, pose):
        if not candidate(item) or pose is None or not np.isfinite(stamp):
            return None
        xy = np.asarray(item.xyz[:2])
        if self.history and stamp <= self.history[-1][0]:
            return None
        self.history = [(s, q) for s, q in self.history if stamp-s <= 1.0
                        and math.dist(xy, q) < .18]
        self.history.append((stamp, xy))
        if len(self.history) < 3 or stamp - self.history[0][0] < .17:
            return None
        track = field.Lock(np.median([q for s, q in self.history], axis=0), stamp, pose)
        track.coarse = True
        return track


def through_door(p):
    """Allow a continuous planned path from a shallow angle in the hall."""
    if p is None:
        return False
    dx = p[0]-13.
    # Leave tight corners to the staged approach. This selects a destination,
    # never a straight-line velocity: A* and live LiDAR still check the jambs.
    return 1.45 < dx <= 4.5 and abs(p[1]-DOOR_Y) <= min(2.4, .75*dx)


def entrance(m, vision, deadline, stats):
    """Scan on the way across the clear strip, without entering the spawn box."""
    p = m.position()
    if p is None:
        return None
    # Avoid a second deceleration, stop and restart in a clear hallway.
    if through_door(p):
        limit = min(10. + math.dist(p[:2], DOOR_VIEW) / .24,
                    deadline-time.monotonic()-8.)
        if limit <= 0.:
            return None
        m.navigate(*DOOR_VIEW, timeout=limit, tolerance=.26)
        p = m.position()
        if p is None:
            return None
    # Use the two-stage route for tight turns or a blocked approach.
    if p[0] > 13.35 and (p[0] > 14.45 or abs(p[1] - DOOR_Y) > .30):
        limit = min(10. + math.dist(p[:2], HALLWAY_WAYPOINT) / .24,
                    deadline-time.monotonic()-18.)
        if limit <= 0.:
            return None
        m.navigate(*HALLWAY_WAYPOINT, timeout=limit, tolerance=.34)
        p = m.position()
        if p is None:
            return None
    if p[0] > 12.6 or p[1] > 10.0:
        limit = min(19., deadline-time.monotonic()-8.)
        if limit <= 0.:
            return None
        # Let the search steer the camera as soon as we cross the door.
        m.navigate(*DOOR_VIEW, timeout=limit, tolerance=.26)
    p = m.position()
    if p is None or not (6.15 < p[0] < 12.72 and 8.96 < p[1] < 9.98):
        return None
    stats['door_s'] = sim_time(m)
    stats['door_xy'] = list(p[:2])
    m.log(f"[entry] doorway t={stats['door_s']} pose={np.round(p, 2)}")
    track = DoorTrack()
    end = min(time.monotonic()+14., deadline-8.)
    hold = 0.
    # A distant corner may only enter the vertical field of view after
    # translating. Stop on a candidate, but never drive towards a single blob.
    try:
        for angle, duration in ((-2.56, 2.5), (-1.93, 2.5), (-2.57, 6.), (-1.50, 3.)):
            until = min(end, time.monotonic()+duration)
            while time.monotonic() < until:
                p = m.position()
                age = time.monotonic() - m._localization_wall
                if (p is None or not sensor_limit(m._localization, age) or age > .38
                        or not (6.08 < p[0] < 12.76 and 8.9 < p[1] < 10.)):
                    m.stop()
                    time.sleep(.04)
                    continue
                err = wrap(angle - p[2])
                if time.monotonic() < hold:
                    m.stop()
                else:
                    vel = np.array([-.32, np.clip(.85*(9.48-p[1]), -.10, .13)])
                    obs = np.asarray(m._localization['obstacles']).reshape(-1, 2)
                    if (p[0] < 9.42 or p[1] < 9.07 or p[1] > 9.77
                            or obstructed(obs, np.array(p[:2]), vel, .36)):
                        vel[:] = 0.
                    cmd = rotation2(-p[2]) @ vel
                    cmd[1] = np.clip(cmd[1], -.24, .24)
                    m.cmd_vel(*map(float, cmd), float(np.clip(1.65*err, -.55, .55)))
                item = vision.ball(timeout=.13)
                if not candidate(item):
                    continue
                now = sim_time(m)
                stamp = m._stamp(vision)
                if now is None or not -.03 <= now-stamp <= .49:
                    continue
                m.stop()
                stats.setdefault('first_seen_s', stamp)
                if time.monotonic() >= hold:
                    hold = time.monotonic()+.85
                    until = min(end, max(hold, until))
                lock = track.observe(item, stamp, m.position())
                if lock is not None:
                    stats['from_door'] = True
                    stats['door_ball'] = lock.xy.tolist()
                    m.log(f'[entry] door track t={stamp:.2f} xy={lock.xy.round(3)}')
                    return lock
    finally:
        m.stop()
    return None


def after_brake(m, track, yaw, setup, deadline):
    """Observe a post-command scan, wait for support, then re-evaluate actual toes."""
    m.stop()
    t0 = sim_time(m)
    end = min(deadline, time.monotonic()+1.6)
    while t0 is not None and time.monotonic() < end:
        p, now = m.position(), sim_time(m)
        if not track.usable(now, p, field.PROFILE):
            return None
        sample = sensors(m, now)
        if (sample and now-t0 >= .43 and m._localization['scan_time'] >= t0+.32
                and time.monotonic()-m._localization_wall < .38 and field.game.ready_sample(sample)):
            rp = contact.attitude(m, sample)
            track.toe_offset = contact.alignment_offset(sample[0], 'left', rp)
            error = body_error(track, p, yaw, setup.standoff_m, setup.lateral('left'), foot_frame=True)
            error[:2] -= track.toe_offset
            return error
        m.stop()
        time.sleep(.026)
    return None


def brake_lead(speed, scan_age, phase):
    """Reserve a scan of travel only if the predicted base is already wide."""
    if phase[5] or abs(phase[3]) > .063 or phase[4] < .213:
        return 0.
    return float(np.clip(speed, 0., .17) * np.clip(.135 - scan_age, .045, .10))


def brake_now(x, predicted, phase, speed, scan_age):
    """Use the first safe landing in reach, retaining the overrun stop."""
    if should_stop(x, predicted, phase):
        return True
    # In the opposite half of the gait the trailing foot keeps advancing
    # after the stop. Reserve up to one scan of motion before the old limit,
    # including when a long predicted stride rules out the preferred stop.
    # Never seek a long step or commit a shot on this prediction alone.
    if not phase[5] and phase[4] >= .211 and abs(phase[3]) < .085:
        lead = float(np.clip(speed, 0., .17) * np.clip(.16-scan_age, .06, .12))
        if x <= .061 and should_stop(x-lead, predicted, phase):
            return True
    if abs(phase[3]) >= .065 or phase[4] < .2071:
        return False
    if phase[5]:
        # With the left foot down and leading, reserve room for settling.
        # Never stop more than 36 mm short of the forecast contact pose.
        forecast = .55*predicted[0]+.45*phase[0]
        allowance = .036 if phase[4] >= .216 else .022
        return bool(x <= min(.092, forecast+allowance))
    return should_stop(x-brake_lead(speed, scan_age, phase), predicted, phase)


def approach_bias(stats):
    """Compensate repeatable side drift only from the preceding measured stop."""
    last = stats.get('last_stop_error')
    if last is None:
        return 0.
    return float(np.clip(.55*last[1], -.019, .019))


def advance(m, vision, model, track, yaw, goal, fit, brake, support, deadline, stats):
    """Walk forward and return the measured stance after the planned brake."""
    cfg = model.setup
    deadline = min(time.monotonic()+28., deadline-5.)
    previous = np.zeros(3)
    next_rgb = -math.inf
    cruise = None
    side_bias = approach_bias(stats)
    try:
        while time.monotonic() < deadline:
            p, now = m.position(), sim_time(m)
            if (not track.usable(now, p, field.PROFILE) or p[1] < 3.34 or
                    time.monotonic()-m._localization_wall > .38):
                return None
            if now >= next_rgb and math.dist(track.xy, p[:2]) > .80:
                item = vision.ball(track.xy, timeout=.06)
                if full_ball(item) and not track.refresh(item.xyz[:2], m._stamp(vision), p):
                    return None
                next_rgb = now+.15
                p, now = m.position(), sim_time(m)
                if (not track.usable(now, p, field.PROFILE) or p[1] < 3.34
                        or time.monotonic()-m._localization_wall > .38):
                    return None
            x, y, a = body_error(track, p, yaw, cfg.standoff_m, cfg.lateral('left'), foot_frame=True)
            on_axis = x > .26
            if on_axis:
                # Turning rotates the measured foot frame. Keep the long walk
                # on the shot line instead of chasing the ball left and right.
                x, y, a = body_error(track, p, yaw, cfg.standoff_m, cfg.lateral('left'))
            if x < -.09 or abs(y) > .5 or abs(a) > .65:
                return None
            if cruise is None:
                cruise, target = plan_pace(model.policy, fit, track.xy, goal, now, x,
                                           vision.keeper.uncertainty)
                stats.update(cruise=cruise, scheduled_launch=target, approach_start=now)
                m.log(f'[entry] pace={cruise:.3f} ETA={target} ball={track.xy.round(3)}')
            stats['closest_stance_m'] = min(stats.get('closest_stance_m', 2.),
                                            float(np.linalg.norm([x, y, .3*a])))
            if x < .48:
                y += side_bias
            if x < .25:
                sample = sensors(m, now)
                if sample is None:
                    return None
                rp = contact.attitude(m, sample)
                age = now-m._localization['scan_time']
                predicted = brake.predict(previous, age, sample, rp)
                phase = support.predict(previous, age, sample, rp)
                if predicted is None or phase is None:
                    return None
                dx, dy, da = predicted
                # Phase predictions guide only the brake trigger. The actual
                # measured feet and current tilt must pass the launch checks.
                if brake_now(x, predicted, phase, previous[0], age):
                    m.log(f'[entry] braking x={x:.3f} lead={bool(phase[5])} '
                          f'predicted stride={phase[3]:.3f} width={phase[4]:.3f}')
                    stats['predicted_base'] = phase[3:5].tolist()
                    stats['preferred_phase'] = bool(phase[5])
                    stats['predicted_stop'] = predicted.tolist()
                    stats['brake_s'] = now
                    error = after_brake(m, track, yaw, cfg, deadline)
                    if error is None:
                        return None
                    stats.setdefault('first_stop_error', error.tolist())
                    stats['last_stop_error'] = error.tolist()
                    stats.setdefault('stops', []).append(dict(
                        preferred=bool(phase[5]), width=float(phase[4]),
                        bias_m=side_bias, error=error.tolist()))
                    m.log(f'[entry] settled error={error.round(3)} forecast={predicted.round(3)}')
                    return error
                if x < .15:
                    y -= .25*dy
                    a -= .45*da + .015
            # Keep moving along the nominal shot axis while turning towards it.
            if x > .45 and now - stats['approach_start'] >= .65:
                cruise = update_pace(cruise, target, now, x)
                stats['last_cruise'] = cruise
            # At 0.13 m/s a full 0.6 s gait period fits within 8 cm.
            # Start slowing early so the preferred foot can land in range.
            if x <= .26:
                vx = float(np.interp(x, [.12, .19, .26], [.13, .15, .17]))
            else:
                vx = min(cruise, x*1.48)
            if abs(y) > .14 or abs(a) > .22:
                vx = 0.
            velocity = np.array([vx, np.clip(1.7*y, -.145, .145)])
            if on_axis:
                velocity = rotation2(a) @ velocity
            previous = np.array([max(0., velocity[0]), np.clip(velocity[1], -.145, .145),
                                 np.clip(1.6*a, -.39, .39)])
            norm = np.linalg.norm(previous)
            if 0. < norm < .12:
                previous *= .12/norm
            if x <= .26 and vx >= .10:
                vision.stance.publish(Empty())
            m.cmd_vel(*map(float, previous))
            time.sleep(.016 if x < .20 else .033)
    finally:
        m.stop()
    return None


def support_turn_sign(heading, side, reach):
    """Keep the target bearing while reducing the ball's lateral toe error."""
    if abs(heading) < .04 and reach > 0.:
        heading += .5 * math.atan2(side, reach)
    return 1. if heading >= 0. else -1.


def resettle(m, track, yaw, deadline, stats, *, setup=None):
    """If feet are staggered, allow a small turn in place before backing off."""
    start = sim_time(m)
    pose = m.position()
    if (not track.usable(start, pose, field.PROFILE) or start-track.stamp > field.PROFILE.blind_s-1.5
            or getattr(track, 'suspect', None) is not None):
        return False
    sign = 1. if wrap(yaw-pose[2]) >= 0. else -1.
    end = min(deadline-5., time.monotonic()+.55)
    stepped = False
    step_time = None
    duration = .16
    lateral_step = 0.
    try:
        while time.monotonic() < end:
            p, now = m.position(), sim_time(m)
            if (not track.usable(now, p, field.PROFILE) or now < start
                    or getattr(track, 'suspect', None) is not None
                    or time.monotonic()-m._localization_wall > .38):
                return False
            if math.dist(p[:2], pose[:2]) > .035:
                # End the turn immediately. A completed step still needs a new
                # stationary measurement before deciding whether to retreat.
                break
            if (stepped and now >= step_time+duration) or abs(wrap(p[2]-pose[2])) >= .042:
                break
            sample = sensors(m, now)
            rp = contact.attitude(m, sample) if sample else None
            if not sample or not field.game.recovery_step(sample, rp, stepped):
                m.stop()
                if stepped:
                    break
                time.sleep(.022)
                continue
            if not stepped:
                step_time = now
                if setup is not None:
                    x, y, a = body_error(track, p, yaw, setup.standoff_m,
                                         setup.lateral('left'), foot_frame=True)
                    toe = contact.alignment_offset(sample[0], 'left', rp)
                    sign = support_turn_sign(a, y-toe[1], setup.standoff_m+x)
                # A longer turn shifts the planted foot sideways when the
                # kicking foot leads. Both feet are checked again after braking.
                _, stride, width = contact.launch_base(sample[0], rp)
                if stride > 0.:
                    duration = .12
                # Repeated yaw corrections can bring the toes closer. Give
                # the gait one sideways weight transfer, with no fore/aft step.
                if setup is not None and width < .198:
                    lateral_step = math.copysign(.126, y-toe[1])
                    duration = .14
            m.cmd_vel(0., lateral_step, 0. if lateral_step else .15*sign)
            stepped = True
            time.sleep(.021)
    finally:
        m.stop()
    if stepped:
        stats['support_turns'] = stats.get('support_turns', 0)+1
    return stepped and track.usable(sim_time(m), m.position(), field.PROFILE)


def launch_check(m, model, track, yaw, goal, fit, deadline, stats):
    """Recheck a single missed scan or foot outlier while the ball lock is valid."""
    def check():
        issue = field.ready(m, model, track, yaw, goal, fit, deadline, stats)
        if issue is not None and isinstance(model, RemoteEntry):
            model.cancel_preparation()
        return issue

    issue = check()
    if issue not in ('stance drift', 'stale stance'):
        return issue
    now, pose = sim_time(m), m.position()
    if (not track.usable(now, pose, field.PROFILE) or now-track.stamp > field.PROFILE.blind_s-1.3
            or getattr(track, 'suspect', None) is not None or time.monotonic() >= deadline-6.):
        return issue
    stats['still_checks'] = stats.get('still_checks', 0)+1
    error = after_brake(m, track, yaw, model.setup, deadline)
    if error is None or getattr(track, 'suspect', None) is not None:
        return 'stale stance'
    if not field.ready_offset(error):
        return issue
    # Require the full support and clearance test again after the fresh scan.
    return check()


def stationary_fit(m, vision, track, deadline, stats):
    """Allow fresh keeper scans only inside the existing stationary ball lock."""
    fit = vision.fit(deadline, 0.)
    if fit is not None:
        return fit
    m.stop()
    pose, now = approach_pose(m, deadline, allow_wait=True)
    if (not track.usable(now, pose, field.PROFILE)
            or getattr(track, 'suspect', None) is not None):
        return None
    budget = min(2.2, field.PROFILE.blind_s-(now-track.stamp)-.45, deadline-time.monotonic()-5.)
    if budget < 1.2:
        return None
    stats['keeper_rescans'] = stats.get('keeper_rescans', 0)+1
    fit = vision.fit(deadline, budget)
    if not track.usable(sim_time(m), m.position(), field.PROFILE):
        return None
    return fit


def settled_line(policy, xy, yaw, pose):
    """Re-aim inside the safe part of the mouth after a small support turn."""
    if pose is None or abs(wrap(pose[2]-yaw)) > .105:
        return None
    x, y = xy
    angle = pose[2]+math.radians(policy.bias_deg)+math.pi/2
    target = x+(y-1.96)*math.tan(angle)
    if not 8.10 <= target <= 10.40:
        return None
    return target, pose[2]


def trim_velocity(error):
    """Only drive axes outside the launch window. Never creep on a good axis."""
    x, y, angle = error
    if field.ready_offset(error):
        return np.zeros(3)
    # If a small rotation can centre the ball, do it before side stepping.
    if abs(x) <= .041 and .032 < abs(y) <= .047 and abs(angle) < .044:
        turn = math.copysign(.15, y)
        if abs(angle - .03*np.sign(turn)) <= .068:
            return np.array([0., 0., turn])
    cmd = np.array([x if abs(x) > .041 else 0.,
                    y if abs(y) > .032 else 0.,
                    angle if abs(angle) > math.radians(4.3) else 0.])
    return .125*cmd/max(1e-8, np.linalg.norm(cmd))


def fine_align(m, track, yaw, setup, deadline, stats):
    """Bound each correction by time and measured displacement, then brake."""
    last_sign = 0.
    for _ in range(2):
        pose, now = approach_pose(m, deadline-5., allow_wait=True)
        if (not track.usable(now, pose, field.PROFILE) or getattr(track, 'suspect', None) is not None
                or time.monotonic() >= deadline-6.):
            return False
        sample = sensors(m, now)
        if not sample:
            return False
        rp = contact.attitude(m, sample)
        error = body_error(track, pose, yaw, setup.standoff_m, setup.lateral('left'), foot_frame=True)
        error[:2] -= contact.alignment_offset(sample[0], 'left', rp)
        if field.ready_offset(error):
            return True
        if (now-track.stamp > field.PROFILE.blind_s-1. or
                np.any(np.abs(error) > [.105, .14, .21])):
            return False
        cmd = trim_velocity(error)
        if cmd[0]*last_sign < 0.:
            # Re-measure after sway instead of reversing a correction.
            break
        if cmd[0]:
            last_sign = np.sign(cmd[0])
        stats['trim_steps'] = stats.get('trim_steps', 0)+1
        m.log(f'[entry] trim error={error.round(3)} velocity={cmd.round(3)}')
        end = min(deadline-5., time.monotonic()+.40)
        stepped = False
        try:
            while time.monotonic() < end:
                p, t = m.position(), sim_time(m)
                if (not track.usable(t, p, field.PROFILE) or t < now
                        or time.monotonic()-m._localization_wall > .38):
                    return False
                if t-now >= .18 or math.dist(p[:2], pose[:2]) > .032 or abs(wrap(p[2]-pose[2])) > .04:
                    break
                reading = sensors(m,t)
                if not reading or not field.game.recovery_step(reading, contact.attitude(m,reading), stepped):
                    break
                m.cmd_vel(*map(float,cmd))
                stepped = True
                time.sleep(.022)
        finally:
            m.stop()
        error = after_brake(m, track, yaw, setup, deadline-5.)
        if error is None:
            return False
        if field.ready_offset(error):
            return True
    error = after_brake(m, track, yaw, setup, deadline-5.)
    return error is not None and field.ready_offset(error)


def nearby_lane(pose, track, yaw, lateral):
    """Keep a confirmed short view on its original shot line."""
    if pose is None or getattr(track, 'coarse', False):
        return False
    forward, side, angle = body_error(track, pose, yaw, 0., lateral)
    return bool(.69 <= forward <= 2.1 and abs(side) < .23 and abs(angle) < .23)


def back_until_visible(m, vision, prior, yaw, deadline, stats, *, extra=False):
    """Stop on the first usable camera frame, then require stationary consensus."""
    origin, start = approach_pose(m, deadline-8., allow_wait=True)
    if origin is None:
        return None
    distance = math.dist(prior, origin[:2])
    request = min(.26, 1.38-distance) if extra else 1.17-distance
    limit = sensing_retreat_distance(origin[:2], yaw, max(0., request))
    direction = -np.array([math.cos(yaw), math.sin(yaw)])
    end = min(deadline-8., time.monotonic()+8.)
    moved = 0.
    try:
        while time.monotonic() < end:
            pose, now = m.position(), sim_time(m)
            age = time.monotonic()-m._localization_wall
            if (pose is None or now is None or now < start or age > .38
                    or not sensor_limit(m._localization, age)
                    or not (5.95 < pose[0] < 12.5 and 3.34 < pose[1] < 9.95)):
                return None
            moved = max(moved, float((np.asarray(pose[:2])-origin[:2])@direction))
            if moved >= limit-.04:
                break
            obs = np.asarray(m._localization['obstacles']).reshape(-1, 2)
            if obstructed(obs, np.array(pose[:2]), direction, .32, length=.48):
                break
            cmd = rotation2(-pose[2]) @ direction * (.18 if distance+moved < .72 else .14)
            m.cmd_vel(*map(float,cmd), float(np.clip(wrap(yaw-pose[2]), -.23, .23)))
            seen = vision.ball(prior, timeout=.07)
            if field.usable_view(seen) and (not extra or moved >= .12):
                m.stop()
                m.log(f'[entry] visible after {moved:.2f} m, brake for RGB-D')
                break
            time.sleep(.015)
    finally:
        m.stop()
        stats['retreat_m'] += moved
        stats.setdefault('view_retreats', []).append(round(moved, 3))
    return field.pair(m, vision, None, deadline, 1.6, stationary=True)


def scan_nearby(m, vision, prior, yaw, deadline):
    """Change the camera angle at the last viewpoint, without crossing the field."""
    origin, _ = approach_pose(m, deadline-8., allow_wait=True)
    if origin is None or not .65 <= math.dist(prior, origin[:2]) <= 2.50:
        return None
    bearing = math.atan2(prior[1]-origin[1], prior[0]-origin[0])
    last = None
    m.log('[entry] scan in place for a fresh close view')
    try:
        for heading in (bearing-.12, bearing+.12, yaw):
            end = min(deadline-7., time.monotonic()+1.7)
            while time.monotonic() < end:
                p, now = approach_pose(m, end, allow_wait=False)
                if p is None:
                    break
                if (math.dist(p[:2], origin[:2]) > .13
                        or not sensor_limit(m._localization, time.monotonic()-m._localization_wall)):
                    return None
                a = wrap(heading-p[2])
                if abs(a) < .045:
                    m.stop()
                else:
                    m.cmd_vel(0., 0., math.copysign(min(.30, max(.14, abs(a))), a))
                seen = vision.ball(prior, timeout=.12)
                if not full_ball(seen) or math.dist(seen.xyz[:2], prior) > .20:
                    continue
                stamp, now = m._stamp(vision), sim_time(m)
                if now is None or not 0 <= now-stamp <= .4:
                    continue
                m.stop()
                if last is not None and 0 < stamp-last[0] <= .8 and math.dist(last[1], seen.xyz[:2]) < .08:
                    p = m.position()
                    if p is not None and time.monotonic()-m._localization_wall < .38:
                        return field.Lock(np.mean([last[1],seen.xyz[:2]],axis=0),stamp,p)
                last = stamp, seen.xyz[:2]
    finally:
        m.stop()
    return None


def entry_strike():
    """Build the entry kick once. Keep feedback and gap previews on the same arc."""
    model = Strike(field.HERE/'entry_strike.npz')
    # The two paths interpolate the very same 250 Hz reference. Preserve the
    # original roll so preparing a second time cannot accumulate corrections.
    t = np.arange(len(model.reference)) / 250.
    u = np.clip(np.minimum((t-.12)/.15, (.47-t)/.14), 0., 1.)
    model.roll_envelope = u*u*(3.-2.*u)
    model.rest_roll = model.reference[:, drive.NAMES.index('left_hip_roll_joint')].copy()
    p = model.policy
    model.policy = TimedPolicy(p.v, p.bias_deg, p.arrival)
    return model


def prepare_instep(model, stride, width):
    """Use the final encoder-derived toe separation, only after launch checks."""
    # A wide stance or a trailing kicking foot leaves room to narrow the
    # swing. With a narrow base and the left foot ahead keep the trained arc.
    # Approximate the lateral toe displacement using the leg lever arm.
    if not (abs(stride) <= .07 and .20 <= width <= .28):
        angle = 0.
    else:
        offset = .5*(width-.216) - .25*max(0., stride) + .55*max(0., -stride)
        angle = float(np.clip(offset/.65, 0., .026))
    model.reference[:, drive.NAMES.index('left_hip_roll_joint')] = (
        model.rest_roll - angle*model.roll_envelope)
    return angle


def shot_line(policy, xy, fit, arrival):
    """Reserve extra room at the posts as the observed shot length grows."""
    goal, yaw = policy.aim(xy) if fit is None else aim(policy, xy, fit, arrival)
    # A small deflection matters most on long kicks. Keep the chosen side,
    # allowing for the left instep's tendency to send a high-X shot wider.
    # Both pace and final clearance use the adjusted line and live keeper fit.
    x, y = xy
    long_shot = float(np.clip((y-6.6)/1.2, 0., 1.))
    inner = float(np.clip(goal, CENTRE-.40, CENTRE+.18))
    if not long_shot or inner == goal:
        return goal, yaw
    goal += long_shot*(inner-goal)
    return goal, math.atan2(1.96-y, goal-x)-math.radians(policy.bias_deg)


class Controller:
    def __init__(self, m):
        self.vision = EntryVision(m)
        self.vision.stance = m.create_publisher(Empty, STANCE_TOPIC, 1)
        with np.load(field.HERE/'entry_guard.npz', allow_pickle=False) as guard:
            self.max_lean = float(guard['limit'])
        if not .045 < self.max_lean < .085:
            raise ValueError('Invalid entry balance calibration')
        self.brake = BrakeModel(field.HERE/'entry_brake.npz')
        self.support = SupportModel(field.HERE/'entry_support.npz')
        self.model = entry_strike()

    def find(self, m, deadline, stats):
        stats.update(from_door=False, first_stop_ready=False, corrections=0)
        track = entrance(m, self.vision, deadline, stats)
        if track is not None:
            return track
        m.log('[entry] no reliable door track, scan rear strip')
        return field.initial_track(m, self.vision, deadline)

    def reacquire(self, m, prior, yaw, deadline, stats):
        """Look along the last sight line, staying local after a near sighting.

        The old estimate only sets a viewing distance. Every return value
        requires a new multi-frame RGB-D observation.
        """
        pose, _ = approach_pose(m, deadline-8., allow_wait=True)
        if pose is None:
            return None
        distance = math.dist(pose[:2], prior)
        if distance > 1.30:
            bearing = math.atan2(prior[1]-pose[1], prior[0]-pose[0])
            if abs(wrap(bearing-pose[2])) > .20 and time.monotonic() < deadline-8.:
                m.navigate(*pose[:2], yaw=bearing, timeout=min(5., deadline-time.monotonic()),
                           tolerance=.18)
        track = None
        if distance > .65:
            track = field.pair(m, self.vision, None, deadline, 1.35, stationary=True)
        if track is None and distance < 1.17:
            track = back_until_visible(m, self.vision, prior, yaw, deadline, stats)
        if track is None and time.monotonic() < deadline-8.:
            # When braking pitches the head up, the sphere may drop below
            # the bottom edge. Open the view locally before any global scan.
            pose, _ = approach_pose(m, deadline-8., allow_wait=True)
            if pose is None:
                return None
            if .70 < math.dist(pose[:2], prior) < 1.32:
                track = back_until_visible(m, self.vision, prior, yaw, deadline, stats, extra=True)
            else:
                track = field.pair(m, self.vision, None, deadline, 1.6, stationary=True)
        if track is None and 'near_ball' in stats:
            track = scan_nearby(m, self.vision, prior, yaw, deadline)
        if track is not None:
            if math.dist(track.xy, prior) < .24:
                track.view_yaw = yaw
            m.log(f'[entry] nearby track t={track.stamp:.2f} xy={track.xy.round(3)}')
        return track

    def approach(self, m, model, vision, track, deadline, stats):
        xy = track.xy.copy()
        fit = vision.fit(deadline, 0.)
        now = sim_time(m)
        if now is None:
            return 'clock', -math.pi/2
        goal, yaw = shot_line(model.policy, xy, fit, now+7.)
        lateral = model.setup.lateral('left')
        previous = getattr(track, 'view_yaw', None)
        local = (previous is not None and track.usable(now, m.position(), field.PROFILE)
                 and nearby_lane(m.position(), track, previous, lateral))
        if local:
            projected = xy[0]+(xy[1]-1.96)*math.tan(previous+math.radians(model.policy.bias_deg)+math.pi/2)
            local = 7.97 <= projected <= 10.53
            if local:
                goal, yaw = projected, previous
        # The entry kick stands 36.5 cm from the ball. Aim for a 1.025 m
        # final walk so even a missed refresh leaves 5.5 cm of travel budget.
        if not local and not field.align_view(m, track, yaw, lateral, deadline, distance=1.39):
            return 'navigation', yaw
        m.stop()
        # Collect the keeper sweep before the close ball lock. Otherwise the
        # sweep uses up part of the ball freshness window before the first step.
        fit = vision.fit(deadline, 2.4)
        # A distant or clipped door observation is a direction cue only.
        check_time = sim_time(m)
        if (local and track.usable(check_time, m.position(), field.PROFILE)
                and check_time-track.stamp < .40):
            fresh = track
        else:
            fresh = field.pair(m, vision, xy, deadline, 1.4, stationary=True)
        if fresh is None and getattr(track, 'coarse', False):
            fresh = field.pair(m, vision, None, deadline, 1.1, stationary=True)
            if fresh is not None and math.dist(fresh.xy, xy) > .42:
                return 'different ball position', yaw
        if fresh is None:
            # If the stationary head view clips the ball, the walking pitch may
            # recover two independent full views before committing to the shot.
            seen = direct.moving_pair(m, vision, xy, yaw, lateral, deadline)
            p = m.position()
            if seen is None or p is None:
                return 'lost before alignment', yaw
            fresh = field.Lock(seen.xyz[:2], m._stamp(vision), p)
        track = fresh
        stats.setdefault('near_view_s', track.stamp)
        m.log(f'[entry] near track t={track.stamp:.2f} xy={track.xy.round(3)}')
        if not (5.28 <= track.xy[1] <= 8.72 and 7.0 <= track.xy[0] <= 11.5):
            return 'out of range', yaw
        if fit is None:
            fit = vision.fit(deadline, 3.8)
        if fit is None:
            return 'keeper not located', yaw
        # Correct the shot line using the nearer RGB-D view before the final walk.
        now = sim_time(m)
        if now is None:
            return 'clock', yaw
        tuned_goal, tuned_yaw = shot_line(model.policy, track.xy, fit, now+5.7)
        if not local and abs(wrap(tuned_yaw-yaw)) < .115:
            goal, yaw = tuned_goal, tuned_yaw
        stats['near_ball'] = track.xy.tolist()
        model.lean_limit = min(model.lean_limit, self.max_lean)
        stats['lean_limit'] = model.lean_limit
        turns_at_start = stats.get('support_turns', 0)
        previous_support_width = None
        vision.active = track
        try:
            settled = advance(m, vision, model, track, yaw, goal, fit,
                              self.brake, self.support, deadline, stats)
            ok = settled is not None and field.ready_offset(settled)
            if stats['approaches'] == 1:
                stats['first_stop_ready'] = ok
            # A near miss can be sensor sway at rest. Give the live launch
            # checks a fresh look before committing another stance change.
            if not ok and settled is not None and np.all(
                    np.abs(settled) <= [.052, .045, math.radians(5.2)]):
                m.log('[entry] recheck near-limit stance at rest')
                ok = True
            for i in range(4):
                if not ok:
                    # Only try local correction on a valid stationary-ball lock.
                    pose, now = approach_pose(m, deadline-5., allow_wait=True)
                    if (not track.usable(now, pose, field.PROFILE)
                            or getattr(track, 'suspect', None) is not None):
                        return 'stale stance', yaw
                    stats['corrections'] += 1
                    if not fine_align(m, track, yaw, model.setup, deadline, stats):
                        return 'alignment', yaw
                fit = stationary_fit(m, vision, track, deadline, stats)
                if fit is None:
                    return 'keeper not located', yaw
                issue = launch_check(m, model, track, yaw, goal, fit, deadline, stats)
                if issue is None:
                    stats['instep_roll_rad'] = prepare_instep(
                        model, stats['launch_stride'], stats['launch_width'])
                    return None, yaw
                if i == 3 or not track.usable(sim_time(m), m.position(), field.PROFILE):
                    break
                ok = False
                if issue in ('unstable support', 'backward lean'):
                    narrowed = False
                    if issue == 'unstable support':
                        sample = sensors(m, sim_time(m))
                        if sample is not None:
                            _, _, width = contact.launch_base(sample[0], contact.attitude(m, sample))
                            narrowed = (width < .193 or (previous_support_width is not None
                                        and width < previous_support_width - .008))
                            previous_support_width = width
                    turns = stats.get('support_turns', 0) - turns_at_start
                    if turns < 2 and (turns == 0 or not narrowed):
                        if not resettle(m, track, yaw, deadline, stats, setup=model.setup):
                            break
                    elif not field.game.reset_support(m, track, deadline, profile=field.PROFILE):
                        break
                    else:
                        stats['support_steps'] = stats.get('support_steps', 0)+1
                    # Both a turn and a backstep invalidate the old toe offset.
                    error = after_brake(m, track, yaw, model.setup, deadline)
                    if error is None:
                        break
                    if abs(error[2]) > .045:
                        line = settled_line(model.policy, track.xy, yaw, m.position())
                        if line is not None:
                            goal, yaw = line
                            stats['reaims'] = stats.get('reaims', 0)+1
                            # No foot displacement. The full launch gate will
                            # recheck the actual feet and crossing time.
                            pose = m.position()
                            if pose is None:
                                return 'stale stance', yaw
                            error = body_error(track, pose, yaw, model.setup.standoff_m,
                                               lateral, foot_frame=True)
                            error[:2] -= track.toe_offset
                    ok = field.ready_offset(error)
                elif issue not in ('stance drift', 'keeper moved'):
                    break
                stats['local_adjustments'] += 1
                m.log(f'[entry] local correction for {issue}')
            return issue, yaw
        finally:
            vision.active = None


def play(m, deadline):
    # The shared inference URL belongs to the room and arm clients. The
    # one-touch actor consumes each sensor packet in this process.
    try:
        controller = Controller(m)
        m.log('[entry] local CPU one-touch model entry_strike.npz')
        return field.play(m, deadline, controller=controller)
    except (ValueError, RuntimeError, OSError) as error:
        return m.fail(f'Entry controller stopped: {error}')
