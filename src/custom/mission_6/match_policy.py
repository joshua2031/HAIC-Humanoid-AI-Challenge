"""M6 match controller for a frozen team kick. Its inputs are public ROS messages."""
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from sensor_msgs.msg import Imu, JointState

from custom.mission_6 import kick, learned_kick as skill
from custom.mission_6.goal_timing import choose, clearance
from custom.mission_6.mission_6 import GOAL, full_ball, sim_time, wrap_angle


@dataclass(frozen=True)
class Strategy:
    push_m: float = .34
    push_speed: float = .23
    shot_range_m: float = 2.70
    blind_s: float = 3.8
    blind_travel_m: float = .66


BOUNDS = np.array([[.16, .52], [.16, .30], [2.3, 3.7], [2.3, 5.], [.45, .85]])


@dataclass(frozen=True)
class Finish:
    view_m: float = 1.80
    close_speed: float = .29
    blind_s: float = 4.8
    blind_travel_m: float = .84
    setup_time_s: float = .8  # Extra confirmation, turning and braking before launch.


FINISH_BOUNDS = np.array([[1.50, 2.10], [.22, .32], [3.2, 5.0], [.65, .95], [0., 2.]])


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1.e-9


def vec3(v):
    return np.array([v.x, v.y, v.z])


def sensors(m, now, *, with_stamp=False):
    joints = m.latest('/joint_states', JointState, timeout=.02)
    imu = m.latest('/imu', Imu, timeout=.02)
    if joints is None or imu is None or now is None:
        return None
    if any(not -.03 <= now-seconds(msg.header.stamp) <= .13 for msg in (joints, imu)):
        return None
    if len(joints.velocity) != len(joints.name) or len(joints.position) != len(joints.name):
        return None
    index = {name:i for i, name in enumerate(joints.name)}
    if not all(n in index for n in kick.NAMES):
        return None
    idx = [index[n] for n in kick.NAMES]
    values = (np.asarray(joints.position)[idx], np.asarray(joints.velocity)[idx],
              vec3(imu.angular_velocity), vec3(imu.linear_acceleration))
    if not all(np.isfinite(v).all() for v in values):
        return None
    if with_stamp:
        return min(seconds(msg.header.stamp) for msg in (joints, imu)), values
    return values


def balanced(sample):
    if sample is None:
        return False
    _, _, gyro, accel = sample
    return np.linalg.norm(gyro[:2]) < 1.15 and accel[2] > 6. and np.linalg.norm(accel[:2]) < 5.5


class Track:
    """Stationary ball anchored to an RGB-D observation and public localization."""
    def __init__(self, xy, stamp, pose):
        self.xy = np.asarray(xy, float)
        self.stamp = stamp
        self.pose = np.asarray(pose[:2], float)

    def usable(self, now, pose, profile):
        return (now is not None and pose is not None and 0. <= now-self.stamp <= profile.blind_s
                and np.linalg.norm(np.asarray(pose[:2]) - self.pose) <= profile.blind_travel_m)

    def refresh(self, xy, stamp, pose):
        if stamp <= self.stamp:
            return True
        if np.linalg.norm(np.asarray(xy) - self.xy) > .14:
            return False
        self.xy = np.asarray(xy, float)
        self.stamp = stamp
        self.pose = np.asarray(pose[:2], float)
        return True


def body_error(track, pose, yaw, forward, lateral, *, foot_frame=False):
    # The world approach line is fixed. At contact the foot rotates with
    # the measured pelvis, so its offset must be checked in that frame.
    heading = pose[2] if foot_frame else yaw
    c, s = math.cos(heading), math.sin(heading)
    delta = track.xy - pose[:2]
    return np.array([c*delta[0] + s*delta[1] - forward,
                     -s*delta[0] + c*delta[1] - lateral, wrap_angle(yaw-pose[2])])


def approach_pose(m, deadline, *, allow_wait):
    """Brake during a missed localization update, never walk on an old pose."""
    limit = min(deadline, time.monotonic() + .42)
    while True:
        pose, now = m.position(), sim_time(m)
        if (now is None or not math.isfinite(now) or time.monotonic() > limit
                or (pose is not None and pose[1] < 3.34)):
            m.stop()
            return None, None
        if pose is not None and time.monotonic()-m._localization_wall <= .38:
            return pose, now
        m.stop()
        if not allow_wait or time.monotonic() >= limit:
            return None, None
        time.sleep(.025)


def close_in(m, vision, track, yaw, forward, lateral, profile, deadline, stats, speed=.30,
             *, contact_ready=None, toe_offset=None, brake_check=None):
    precision_stop = contact_ready is not None
    ready = contact_ready or kick.ready
    end = min(deadline, time.monotonic() + 13.)
    next_frame = 0.
    first_brake = True
    try:
        while time.monotonic() < end:
            pose, now = approach_pose(m, end, allow_wait=precision_stop)
            if pose is None:
                m.log('[mission 6] close approach interrupted by localization or field boundary')
                return False
            # With the 35 degree head camera a full ball below 80 cm is out
            # of frame. Keep polling localization instead of blocking on RGB-D.
            if now >= next_frame and (not precision_stop or math.dist(track.xy, pose[:2]) > .80):
                seen = vision.ball(track.xy, timeout=.06)
                if full_ball(seen) and not track.refresh(seen.xyz[:2], m._stamp(vision), pose):
                    m.log('[mission 6] new RGB-D location disagrees with the stationary track')
                    return False
                next_frame = now + .17
                pose, now = approach_pose(m, end, allow_wait=precision_stop)
            if not track.usable(now, pose, profile):
                if pose is not None and now is not None:
                    distance = np.linalg.norm(np.asarray(pose[:2])-track.pose)
                    m.log(f'[mission 6] visibility budget exceeded: age {now-track.stamp:.2f}s, '
                          f'travel {distance:.2f}m since the last full frame')
                return False
            offset = track.toe_offset if brake_check is not None else toe_offset
            target_forward, target_lateral = forward, lateral
            if offset is not None:
                target_forward += offset[0]
                target_lateral += offset[1]
            x, y, a = body_error(track, pose, yaw, target_forward, target_lateral)
            if precision_stop and x < .20:
                x, y, a = body_error(track, pose, yaw, target_forward,
                                     target_lateral, foot_frame=True)
            err = float(np.linalg.norm([x, y, .3*a]))
            stats['closest_stance_m'] = min(stats.get('closest_stance_m', 2.), err)
            # Leave room for the last step in flight. This is only a brake
            # trigger. The strict post-stop tolerances still apply.
            early = precision_stop and first_brake and 0. < x < .078 and abs(y) < .045 and abs(a) < .09
            if isinstance(profile, Finish) and (early or ready([x, y, a])):
                # Brake as soon as the existing launch tolerance is met. Recheck after the stop.
                m.stop()
                first_brake = False
                error = None
                if brake_check is not None:
                    error = brake_check(end)
                    if error is None:
                        return False
                else:
                    # Give the localization publisher time for a post-stop scan.
                    time.sleep(.26 if precision_stop else .16)
                pose, now = approach_pose(m, end, allow_wait=precision_stop)
                if not track.usable(now, pose, profile):
                    return False
                if error is None:
                    error = body_error(track, pose, yaw, target_forward,
                                       target_lateral, foot_frame=precision_stop)
                m.log(f'[mission 6] stance after brake {error.round(3)}, track age {now-track.stamp:.2f}s')
                if ready(error):
                    return True
                continue
            if -.020 < x < .022 and abs(y) < .010 and abs(a) < .027:
                return True
            if x < -.09 or abs(y) > .52 or abs(a) > .70:
                return False
            limit = min(speed, .16) if precision_stop and x < .26 else speed
            vx = np.clip(1.5*x, -.08, limit) if abs(y) < .11 and abs(a) < .22 else 0.
            cmd = np.array([vx, np.clip(y*1.55, -.13, .13), np.clip(a*1.5, -.40, .40)])
            # The stock walking policy suppresses its phase for commands below 0.1.
            norm = float(np.linalg.norm(cmd))
            if 0. < norm < .12:
                cmd *= .12/norm
            m.cmd_vel(*map(float, cmd))
            time.sleep(.035)
        return False
    finally:
        m.stop()


def run_motion(m, actor, foot, power, deadline, *, recover=None):
    start = sim_time(m)
    if start is None or not balanced(sensors(m, start)) or not m._kick_commands.get_subscription_count():
        return False, False
    if not m._kick_gains.get_subscription_count():
        return False, False
    gains = JointState(name=list(kick.NAMES), position=kick.KP, velocity=kick.KD)
    m._kick_gains.publish(gains)
    last = -skill.DT
    sent = complete = False
    try:
        until = min(deadline, time.monotonic()+4.)
        while time.monotonic() < until:
            if m.position() is None:
                break
            now = sim_time(m)
            if now is None:
                break
            elapsed = now-start
            if elapsed < 0. or elapsed-last > .10:
                break
            if elapsed-last < skill.DT-.001:
                time.sleep(.002)
                continue
            sample = sensors(m, now)
            if sample is None:
                break
            if elapsed < .10:
                m._kick_gains.publish(gains)
            obs = skill.observation(elapsed, foot, power, *sample, actor.setup)
            cmd = skill.target(actor.action(obs), elapsed, foot, power, actor.setup)
            if m.respawns != m._generation:
                break
            m._kick_commands.publish(JointState(name=list(kick.NAMES), position=cmd.tolist()))
            last, sent = elapsed, True
            if elapsed >= actor.setup.duration:
                complete = True
                break
    finally:
        if sent and m.respawns == m._generation:
            m._kick_commands.publish(JointState(name=list(kick.NAMES), position=kick.REST.tolist()))
        m.stop()
    if not complete:
        return sent, False
    if recover is not None:
        return True, recover(m, deadline)
    # Join the active walking policy, then require consecutive balanced samples.
    t0, steady = sim_time(m), None
    end = min(deadline, time.monotonic()+6.)
    try:
        while t0 is not None and time.monotonic() < end:
            now, pose = sim_time(m), m.position()
            if now is None or pose is None or not (5.9 < pose[0] < 12.5 and 3.15 < pose[1] < 9.85):
                break
            if sensors_now := sensors(m, now):
                if now-t0 >= .20 and now-t0 < .20+skill.WALK_SECONDS:
                    m.cmd_vel(skill.WALK_BACK, 0., 0.)
                else:
                    m.stop()
                if balanced(sensors_now):
                    steady = now if steady is None else steady
                else:
                    steady = None
                if now-t0 >= .20+skill.WALK_SECONDS and steady is not None and now-steady >= .24:
                    return True, True
            else:
                m.stop()
            time.sleep(.025)
    finally:
        m.stop()
    return True, False


def tap(m, track, heading, profile, deadline):
    direction = np.array([np.cos(heading), np.sin(heading)])
    origin, now = m.position(), sim_time(m)
    if not track.usable(now, origin, profile) or not balanced(sensors(m, now)):
        return False
    start, side, angle = body_error(track, origin, heading, 0., 0.)
    if not .32 <= start <= .46 or abs(side) > .035 or abs(angle) > .085:
        return False
    # Commit from an observed stance to one short odometry-limited step through the contact point.
    stroke = min(.55, max(0., start-.25) + profile.push_m)
    end = min(deadline, time.monotonic()+5.5)
    sent = False
    try:
        while time.monotonic() < end:
            pose, now = m.position(), sim_time(m)
            if pose is None or now is None or time.monotonic()-m._localization_wall > .38 or pose[1] < 3.37:
                break
            _, lateral, yaw = body_error(track, pose, heading, 0., 0.)
            travel = float(direction @ (np.asarray(pose[:2]) - origin[:2]))
            sample = sensors(m, now)
            if (travel >= stroke or abs(lateral) > .13 or abs(yaw) > .20 or
                    sample is None or np.linalg.norm(sample[2][:2]) > 2.5):
                break
            if direction[1] < 0 and pose[1] + direction[1]*.10 < 3.34:
                break
            m.cmd_vel(profile.push_speed, float(np.clip(lateral, -.07, .07)), float(np.clip(yaw, -.18, .18)))
            sent = True
            time.sleep(.045)
    finally:
        m.stop()
    return sent


def launch_delay(fit, ball, target_x, now, travel, remaining):
    """Use the earliest clear shot while the ball track is valid, including braking time."""
    for delay in np.arange(.15, min(remaining-.06, 1.5), .05):
        if clearance(fit, now+travel+delay, ball, target_x) >= 0.:
            return float(delay)
    return None


def wait_at_view(m, ball, fit, target_x, yaw, setup, finish, deadline):
    """Spend keeper wait time where the camera can still see the stationary ball."""
    now, pose = sim_time(m), m.position()
    if now is None or pose is None:
        return
    along = (ball-np.asarray(pose[:2])) @ [math.cos(yaw), math.sin(yaw)]
    approach = max(0., along-setup.standoff_m)/finish.close_speed + finish.setup_time_s
    arrival = .35 + max(0., ball[1]-2.60)/1.85
    choice = choose(fit, ball, now, approach+arrival, target_x)
    if choice is None:
        return
    until = now + choice[1]
    end = min(deadline, time.monotonic()+4.)
    while time.monotonic() < end and now is not None and now < until:
        m.position()
        m.stop()
        time.sleep(.04)
        now = sim_time(m)


def paired_view(m, vision, ball, deadline):
    until = min(deadline, time.monotonic()+3.5)
    while time.monotonic() < until:
        candidate = vision.ball(ball, timeout=.40)
        if full_ball(candidate):
            confirmed = m._confirm(vision, candidate, deadline)
            if confirmed is not None:
                return confirmed
    return None


def reobserve(m, vision, ball, yaw, deadline, first, stats, fast):
    # Never reuse the pre-contact location to act. Verify a new pair before moving back.
    if fast and time.monotonic() < deadline:
        checked = paired_view(m, vision, None, min(deadline, time.monotonic()+.85))
        if checked is not None:
            return checked
    for distance in (first, 1.95-first):
        if time.monotonic() >= deadline:
            break
        stats['retreat_m'] += m._back_for_view(yaw, deadline, requested=distance)
        checked = paired_view(m, vision, None if fast else ball, deadline)
        if checked is not None:
            return checked
    return None


def play(m, vision, item, deadline, motion_path, strategy_path):
    actor = skill.Actor(motion_path)
    config = json.loads(Path(strategy_path).read_text())
    checksum = skill.digest(motion_path)
    if config['motion_sha256'] != checksum:
        raise ValueError('Strategy was fitted with a different motion checkpoint.')
    profile = Strategy(**config['strategy'])
    finish = Finish(**config['finish']) if 'finish' in config else None
    shot_first = config.get('objective') == 'shot'
    if shot_first and finish is None:
        raise ValueError('A shot search requires final approach settings.')
    stats = dict(motion_sha256=checksum, retreat_m=0., swings=0, recovered=0, dribble_attempts=0, observed_taps=0,
                 observed_shots=0, lost_tracks=0, missed_views=0, longest_tap_streak=0, blocked={})
    def blocked(reason):
        stats['blocked'][reason] = stats['blocked'].get(reason, 0) + 1
        m.log(f'[mission 6] withheld contact: {reason}')
    m._prepare_joints()
    sensors(m, sim_time(m))
    m.log(f'[mission 6] frozen kick {checksum[:12]} and strategy active')
    streak = 0
    observed = []
    attempt_limit = int(os.environ.get('HAIC_M6_PRACTICE_ATTEMPTS', '18'))
    for attempt in range(min(attempt_limit, 18)):
        if time.monotonic() >= deadline:
            break
        ball = np.asarray(item.xyz[:2])
        observed.append(ball.tolist())
        if 6.95 < ball[0] < 11.55 and .72 < ball[1] < 1.90:
            m.stop()
            other = m._confirm(vision, item)
            if other is not None and np.linalg.norm(np.asarray(other.xyz[:2])-ball) < .12:
                break
        if ball[1] < 3.05:
            break
        aim = GOAL.copy()
        distance = np.linalg.norm(aim-ball)
        # Long advances stay well outside the keeper strip. Close shots retain the timing gate.
        advance = shot_first and ball[1] >= 5.8 and distance <= profile.shot_range_m
        shoot = distance <= profile.shot_range_m and ball[1] < 5.8
        fit = None
        if shoot:
            fit = vision.learn_timing(deadline)
            now = sim_time(m)
            if fit is not None and now is not None:
                choice = choose(fit, ball, now, 1.3)
                if choice is not None:
                    straight = np.clip(ball[0], 7.72, 10.78)
                    aim[0] = straight if finish else choice[0]
                    if shot_first:
                        aim[0] = straight + config['aim_blend']*(choice[0]-straight)
            shoot = fit is not None
        shoot = shoot or advance
        heading = math.atan2(*(aim-ball)[::-1])
        foot = 'left' if (attempt + int(ball[0] < GOAL[0])) % 2 == 0 else 'right'
        yaw = actor.setup.yaw(heading, foot) if shoot else heading
        moved = swung = False
        # Sample several separate frames at a viewing distance. A single empty frame is common after braking.
        view_distance = (1.55, 1.85, 2.10)[stats['missed_views'] % 3]
        if finish:
            view_distance = (finish.view_m, 2.05, 1.65)[stats['missed_views'] % 3]
        if m._approach_behind(ball, yaw, min(40., max(1., deadline-time.monotonic())),
                              standoff=view_distance, view_tolerance=.17 if finish else .10):
            if finish and shoot and not advance:
                wait_at_view(m, ball, fit, float(aim[0]), yaw, actor.setup, finish, deadline)
            checked = paired_view(m, vision, ball, deadline)
            if checked is None:
                stats['missed_views'] += 1
                m.log(f'[mission 6] no paired view after braking at {view_distance:.2f} m')
            pose = m.position()
            if checked is not None and pose is not None:
                ball = np.asarray(checked.xyz[:2])
                track = Track(ball, m._stamp(vision), pose)
                forward = actor.setup.standoff_m if shoot else .40
                lateral = actor.setup.lateral(foot) if shoot else 0.
                approach = finish if finish and shoot else profile
                speed = finish.close_speed if finish else .30
                aligned = close_in(m, vision, track, yaw, forward, lateral, approach, deadline, stats, speed)
                now, pose = sim_time(m), m.position()
                if aligned and track.usable(now, pose, approach):
                    if shoot:
                        crossing = max(0., track.xy[1]-2.60) / max(.4, -math.sin(heading))
                        if advance:
                            # Recheck the distance after the last full observation, before committing.
                            power, delay = 1.2, 0. if track.xy[1] >= 5.8 else None
                        elif finish:
                            power = 1.2
                            delay = launch_delay(fit, track.xy, float(aim[0]), now, .35+crossing/1.85,
                                                 finish.blind_s-(now-track.stamp))
                        else:
                            power = float(np.clip(kick.strength(np.linalg.norm(aim-track.xy)), .85, 1.2))
                            choice = choose(fit, track.xy, now, .35+kick.flight_to_keeper(crossing, power), float(aim[0]))
                            delay = choice[1] if choice is not None and choice[2] >= 0. else None
                        if delay is not None:
                            trigger = now + delay
                            while now < trigger and time.monotonic() < deadline:
                                pose, now = m.position(), sim_time(m)
                                if not track.usable(now, pose, approach):
                                    break
                                time.sleep(.02)
                            pose, now = m.position(), sim_time(m)
                            if not track.usable(now, pose, approach):
                                blocked('ball track expired during keeper wait')
                            elif now < trigger:
                                blocked('keeper window beyond deadline')
                            elif not balanced(sensors(m, now)):
                                blocked('missing or unstable pre-kick IMU/joints')
                            elif not kick.ready(body_error(track, pose, yaw, forward, lateral)):
                                blocked('stance drifted during keeper wait')
                            else:
                                m.log(f'[mission 6] launching {foot} kick, power {power:.2f}, track age {now-track.stamp:.2f}s')
                                swung, recovered = run_motion(m, actor, foot, power, deadline)
                                stats['swings'] += int(swung)
                                stats['recovered'] += int(recovered)
                                if not swung:
                                    blocked('joint publisher or fresh sensors unavailable')
                        else:
                            blocked('advance too close to keeper' if advance else 'no open keeper window')
                    else:
                        moved = tap(m, track, yaw, profile, deadline)
                        stats['dribble_attempts'] += int(moved)
                        if not moved:
                            blocked('tap stance, balance or sensor gate')
                else:
                    stats['lost_tracks'] += 1
        # Discard the old track after any touch or uncertainty, and find the ball again.
        if finish:
            item = reobserve(m, vision, ball, yaw, deadline, config.get('first_retreat_m', 1.35),
                             stats, shot_first)
            found = item
        else:
            m._back_for_view(yaw, deadline)
            found = m._find_ball(vision, ball, search=False)
        if not full_ball(found) and time.monotonic() < deadline-5.:
            found = m._find_ball(vision, ball, search=True)
        if not finish or item is None:
            item = m._confirm(vision, found) if full_ball(found) else None
        if item is None:
            break
        travel = np.asarray(item.xyz[:2])-ball
        progress = float(travel @ [np.cos(heading), np.sin(heading)])
        good_tap = moved and .15 <= progress <= 1.1 and np.linalg.norm(travel) <= 1.35
        stats['observed_taps'] += int(good_tap)
        stats['observed_shots'] += int(swung and progress > .25)
        streak = streak + 1 if good_tap else 0
        stats['longest_tap_streak'] = max(stats['longest_tap_streak'], streak)
        m.log(f'[mission 6] approach {attempt+1}, visual progress {progress:.2f} m, {stats}')
    return m.result(ball_observations=observed, **stats)
