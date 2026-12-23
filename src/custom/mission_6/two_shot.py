"""Default M6 controller. All live geometry comes from RGB-D and public localization."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import time

import numpy as np

from custom.mission_6 import contact, kick, learned_kick as skill, post_shot
from custom.mission_6.goal_timing import choose, clearance, fit_keeper
from custom.mission_6.match_policy import (
    Finish, Track, balanced, body_error, close_in, paired_view, run_motion, sensors,
)
from custom.mission_6.mission_6 import GoalVision, full_ball, sim_time, wrap_angle
from custom.perception import WorldDetection


# Calibrated for the team's frozen PPO + distance fit. Other checkpoints need
# separate measurements for the power curve, yaw offsets and crossing times.
CHECKSUM = '24a4bb6a76eee476dbfa21d7eafd0e1759902efa0ecd385f486f3ad28bfe5fc5'
PROFILE = Finish(view_m=1.90, close_speed=.30, setup_time_s=1.5, blind_travel_m=.95)
FINISH_Y = 5.10
YAW_CORRECTION = {'left': -5., 'right': 10.5}


class TeamKick:
    """Use the same residual policy through the existing team SSH tunnel."""
    def __init__(self, setup):
        from custom.team_inference import TeamInference
        self.setup = setup
        self.client = TeamInference(timeout=.08)

    def action(self, observation):
        start = time.monotonic()
        reply = self.client.request('/v1/m06/action', {'observation': observation.tolist()})
        if reply.get('motion_sha256') != CHECKSUM:
            raise RuntimeError('team M6 checkpoint differs from two-shot calibration')
        if time.monotonic()-start > .075:
            raise RuntimeError('late team M6 action')
        action = np.asarray(reply.get('action'), dtype=float)
        if action.shape != (skill.ACT,) or not np.isfinite(action).all():
            raise ValueError('invalid team M6 action')
        return action


def advance_power(y):
    return float(np.interp(y, [5.75, 6.40, 7.05, 7.75], [.85, 1., 1.10, 1.20]))


@dataclass(frozen=True)
class Shot:
    foot: str
    yaw: float
    target_x: float
    finish: bool


def plan(ball, pose, setup, previous=None, *, blocked=None):
    x, y = ball
    target_x = float(np.clip(x, 7.90, 10.60))
    # A central finish crosses the fastest part of the keeper's movement.
    # Aim inside the nearer post if there is range for that small detour.
    if 4.10 <= y <= 4.90 and abs(x-9.25) <= .40:
        target_x = 8.15 if x < 9.25 else 10.35
    heading = math.atan2(1.25-y, target_x-x)
    options = []
    for foot, correction in YAW_CORRECTION.items():
        if foot == blocked:
            continue
        yaw = float(setup.yaw(heading, foot) + math.radians(correction))
        side = np.array([-math.sin(yaw), math.cos(yaw)])
        error = float((ball-np.asarray(pose[:2])) @ side) - setup.lateral(foot)
        # Prefer the foot requiring less side stepping. Bias the retry away
        # from a foot that just failed to advance the ball.
        cost = abs(error) + .2*abs(wrap_angle(yaw-pose[2])) + .55*(foot == previous)
        options.append((cost, Shot(foot, yaw, target_x, bool(y <= FINISH_Y))))
    return min(options, key=lambda option: option[0])[1]


@dataclass
class AlignmentRetry:
    """Do not repeat an unsuccessful approach from the same side indefinitely."""
    foot: str | None = None
    ball: tuple | None = None
    count: int = 0

    def update(self, foot, xy, reason, swung):
        if swung or self.ball is None or math.dist(self.ball, xy) > .15:
            self.foot, self.ball, self.count = None, None, 0
        if swung or reason not in ('unstable support', 'stance drift', 'alignment'):
            return
        if self.foot != foot:
            self.foot, self.ball, self.count = foot, tuple(xy), 0
        self.count += 1

    def blocked(self, xy):
        if self.count >= 2 and math.dist(self.ball, xy) <= .15:
            return self.foot
        return None


def crossing_time(ball, target_x):
    """From the first joint command to the centre of the keeper strip."""
    cosine = (ball[1]-1.25) / math.hypot(target_x-ball[0], ball[1]-1.25)
    return .35 + max(0., ball[1]-2.60) / (1.85*max(.4, cosine))


def best_delay(fit, ball, target_x, now, remaining):
    if fit is None or remaining <= .20:
        return None
    travel = crossing_time(ball, target_x)
    # Search all reachable slots. Waiting longer than one period cannot help.
    slots = ((clearance(fit, now+dt+travel, ball, target_x)-.03*dt, float(dt))
             for dt in np.arange(.12, min(3., remaining-.08), .05))
    value, delay = max(slots, default=(-math.inf, 0.))
    return delay if value >= 0. else None


class SoccerVision(GoalVision):
    def learn_timing(self, deadline):
        now = sim_time(self.mission)
        if now is None:
            return None
        self.samples = [(t, x) for t, x in self.samples if 0 <= now-t <= 30.]
        return super().learn_timing(deadline)

    def world(self, frame, detection, transform=None):
        item = super().world(frame, detection, transform)
        if item is None or not full_ball(item) or transform is None:
            return item
        # The shared detector samples the front surface and adds 7 cm. For a
        # complete close-up use the full 11 cm radius and level the measured
        # plane about the pelvis. Clipped observations are only used to turn.
        xyz = np.array(item.xyz)
        ray = xyz-transform[:3, 3]
        xyz += .04*ray/max(np.linalg.norm(ray), 1.e-6)
        if frame.floor_plane is not None:
            slope = np.asarray(frame.floor_plane[:2])
            if np.linalg.norm(slope) < .15:
                xyz[:2] += slope*(xyz[2]-.79)
        return WorldDetection(detection, tuple(map(float, xyz)))


class StationaryBall(Track):
    """Use a fixed ball estimate while walking and reject inconsistent frames."""
    toe_offset = None

    def refresh(self, xy, stamp, pose):
        if stamp <= self.stamp:
            return True
        observed = np.asarray(xy, float)
        if not np.isfinite(observed).all() or np.linalg.norm(observed-self.xy) > .14:
            return False
        # A single image during a step may use an older TF. Do not let
        # that image replace the entire estimate acquired at rest.
        self.xy += .25*(observed-self.xy)
        self.pose = np.asarray(pose[:2], float)
        self.stamp = stamp
        return True


def contact_ready(error):
    # Limits in the measured foot frame for this checkpoint only.
    return bool(np.all(np.abs(error) <= [.040, .028, math.radians(3.)]))


def ready_sample(sample):
    if not balanced(sample):
        return False
    q, dq, gyro, _ = sample
    return (np.linalg.norm(gyro) < .65 and np.linalg.norm(dq[:12]) < 1.3
            and np.max(np.abs(q[:12]-kick.REST[:12])) < .20)


def recovery_step(sample, rp, walking):
    """Hysteresis prevents restarting the gait during a single support phase."""
    if sample is None or not np.isfinite(rp).all():
        return False
    _, dq, gyro, accel = sample
    if walking:
        return (abs(rp[0]) < .24 and -.44 < rp[1] < .22 and np.linalg.norm(gyro[:2]) < 2.2
                and np.linalg.norm(dq[:12]) < 10. and accel[2] > 1.)
    return (balanced(sample) and abs(gyro[1]) < .43 and np.linalg.norm(dq[:12]) < 4.
            and contact.supported(sample, rp, recovering=True))


def recover(m, deadline):
    """Hand off to the stock gait only after fresh, supported sensor readings."""
    start = sim_time(m)
    # A slow simulator can use the entire motion budget before the final
    # 0.24 s of stationary samples arrive. Allow only observation after that.
    walk_end = min(deadline, time.monotonic()+5.)
    end = min(deadline, walk_end+2.)
    eligible = steady = last = None
    peak_pitch = 0.
    walking = False
    walked = 0.
    pauses = 0
    try:
        while start is not None and time.monotonic() < end:
            if walking and time.monotonic() >= walk_end:
                m.stop()
                walking = False
            pose, now = m.position(), sim_time(m)
            if (now is None or now < start or pose is None
                    or not (5.9 < pose[0] < 12.5 and 3.15 < pose[1] < 9.85)):
                break
            reading = sensors(m, now, with_stamp=True)
            if reading is None or time.monotonic()-m._localization_wall > .4:
                m.stop()
                eligible = steady = last = None
                walking = False
                time.sleep(.02)
                continue
            stamp, sample = reading
            if last is not None and stamp == last:
                time.sleep(.01)
                continue
            if last is not None and not 0. < stamp-last <= .12:
                walking = False
                eligible = steady = None
            if walking:
                walked += stamp-last
            last = stamp
            rp = contact.attitude(m, sample)
            peak_pitch = max(peak_pitch, abs(rp[1]))
            ok = recovery_step(sample, rp, walking)
            if not ok:
                pauses += int(walking)
                eligible = None
            elif eligible is None:
                eligible = stamp
            # The external joint command is released after 0.2 seconds. Once
            # the calibrated backstep ends, verify stability at zero velocity.
            walking = (ok and time.monotonic() < walk_end
                       and stamp-start >= .20 and stamp-eligible >= .06
                       and walked < skill.WALK_SECONDS and stamp-start < 2.3)
            if walking:
                m.cmd_vel(skill.WALK_BACK, 0., 0.)
            else:
                m.stop()
            if (not walking and (walked >= skill.WALK_SECONDS or stamp-start >= 2.3)
                    and ready_sample(sample) and contact.supported(sample, rp)):
                if steady is None:
                    steady = stamp
                if stamp-steady >= .24:
                    m.log(f'[mission 6] stable at rest after {stamp-start:.2f}s, '
                          f'backstep {walked:.2f}s, pauses {pauses}, peak pitch {peak_pitch:.2f}')
                    return True
            else:
                steady = None
            time.sleep(.018)
    finally:
        m.stop()
    m.log(f'[mission 6] balance timeout, backstep {walked:.2f}s, pauses {pauses}, '
          f'peak pitch {peak_pitch:.2f}')
    return False


def check_stance(m, track, shot, setup, fit, deadline):
    """Stay still for consecutive fresh joint/IMU samples and recheck at launch."""
    now = sim_time(m)
    if not track.usable(now, m.position(), PROFILE):
        return 'stale track'
    remaining = PROFILE.blind_s-(now-track.stamp)
    delay = best_delay(fit, track.xy, shot.target_x, now, remaining) if shot.finish else .12
    if delay is None:
        return 'no clear crossing'
    trigger = now + delay
    steady = None
    checked = delay < .35
    while time.monotonic() < deadline-4.:
        m.stop()
        pose, now = m.position(), sim_time(m)
        if not track.usable(now, pose, PROFILE) or time.monotonic()-m._localization_wall > .4:
            return 'stale stance'
        if pose[1] < 3.34 or not 5.95 < pose[0] < 12.55:
            return 'outside kick area'
        measurement = sensors(m, now, with_stamp=True)
        if (measurement is not None and ready_sample(measurement[1])
                and contact.supported(measurement[1], contact.attitude(m, measurement[1]))):
            stamp = measurement[0]
            if steady is None or stamp < steady:
                steady = stamp
        else:
            steady = None
        # Check once as soon as the gait has settled. Waiting until the
        # keeper window to notice a bad stance wastes the correction budget.
        if (now >= trigger or not checked) and steady is not None and stamp-steady >= .08:
            error = body_error(track, pose, shot.yaw, setup.standoff_m, setup.lateral(shot.foot),
                               foot_frame=True)
            sample = measurement[1]
            rp = contact.attitude(m, sample)
            safe, stride, width = contact.launch_base(sample[0], rp)
            m.log(f'[mission 6] foot separation forward={stride:.3f} lateral={width:.3f}')
            if not safe:
                return 'unstable support'
            # A standing foot can differ from its calibrated location. Do
            # not chase a swing-foot measurement while the robot is walking.
            track.toe_offset = contact.alignment_offset(sample[0], shot.foot, rp)
            pelvis_ok = abs(error[0]) <= .046 and abs(error[1]) <= .033
            error[:2] -= track.toe_offset
            m.log(f'[mission 6] toe correction {track.toe_offset.round(3)}')
            if not pelvis_ok or not contact_ready(error):
                m.log(f'[mission 6] settled stance outside limits {error.round(3)}')
                return 'stance drift'
            if now < trigger:
                checked = True
                continue
            if shot.finish:
                crossing = now+crossing_time(track.xy, shot.target_x)
                gap = clearance(fit, crossing, track.xy, shot.target_x)
                if gap < 0.:
                    return 'keeper moved'
                m.log(f'[mission 6] keeper crossing t={crossing:.2f} margin={gap:.2f}m')
            m.log(f'[mission 6] launch stance {error.round(3)} t={now:.2f}')
            return None
        if now > trigger+.4:
            return 'unsettled joints'
        time.sleep(.015)
    return 'deadline'


def wait_visible(m, vision, xy, shot, setup, fit, deadline):
    """Schedule the approach while the camera can still observe the ball."""
    pose, now = m.position(), sim_time(m)
    if now is None or pose is None:
        return
    walk = max(0., math.dist(xy, pose[:2])-setup.standoff_m) / PROFILE.close_speed
    arrival = walk + PROFILE.setup_time_s + crossing_time(xy, shot.target_x)
    slot = choose(fit, xy, now, arrival, shot.target_x)
    if slot is None:
        return
    trigger = now+slot[1]
    end = min(deadline, time.monotonic()+4.)
    while time.monotonic() < end and now is not None and now < trigger:
        m.position()
        m.stop()
        frame = vision.frame(timeout=.15, fresh=True)
        if frame is not None:
            vision._transform(frame)
        now = sim_time(m)


def reset_support(m, track, deadline, *, profile=PROFILE):
    """Take one short step away from the ball, staying inside the track budget."""
    start = sim_time(m)
    pose = m.position()
    if (not track.usable(start, pose, profile) or start-track.stamp > profile.blind_s-1.5
            or not (6.1 < pose[0] < 12.3 and 3.4 < pose[1] < 9.5)):
        return False
    limit = min(deadline-4., time.monotonic()+.36)
    stepped = False
    try:
        while time.monotonic() < limit:
            now, current = sim_time(m), m.position()
            if (not track.usable(now, current, profile) or now < start
                    or time.monotonic()-m._localization_wall > .38):
                return False
            if now-start >= .18 or math.dist(pose[:2], current[:2]) >= .04:
                break
            sample = sensors(m, now)
            if sample is None or not recovery_step(sample, contact.attitude(m, sample), stepped):
                return False
            m.cmd_vel(skill.WALK_BACK, 0., 0.)
            stepped = True
            time.sleep(.025)
    finally:
        m.stop()
    if not stepped:
        return False
    time.sleep(.24)
    return track.usable(sim_time(m), m.position(), profile)


def attempt(m, vision, xy, shot, actor, deadline, stats):
    """Reacquire after navigation, then perform at most one kick."""
    dist = (PROFILE.view_m, 2.10, 1.78)[stats['missed_views'] % 3]
    pose = m.position()
    if pose is None:
        return 'navigation'
    direction = np.array([math.cos(shot.yaw), math.sin(shot.yaw)])
    delta = xy - pose[:2]
    # A short retreat may already have put the ball in a useful view. Avoid
    # a full path-planning turn for a correction of just a few centimetres.
    in_view = (1.56 <= delta @ direction <= 2.20
               and abs(delta @ [-direction[1], direction[0]]-actor.setup.lateral(shot.foot)) < .28
               and abs(wrap_angle(shot.yaw-pose[2])) < .20)
    if not in_view:
        if not m._approach_behind(xy, shot.yaw, min(36., deadline-time.monotonic()),
                                  standoff=dist, view_tolerance=.16):
            return 'navigation'
    m.stop()
    fit = None
    if shot.finish:
        fit = vision.learn_timing(deadline)
        if fit is None:
            return 'keeper not located'
        wait_visible(m, vision, xy, shot, actor.setup, fit, deadline)
    checked = paired_view(m, vision, xy, deadline)
    pose = m.position()
    if checked is None or pose is None:
        stats['missed_views'] += 1
        return 'no stationary pair'
    track = StationaryBall(checked.xyz[:2], m._stamp(vision), pose)
    if np.linalg.norm(track.xy-xy) > .25:
        return 'ball moved'
    for adjustment in range(2):
        aligned = close_in(m, vision, track, shot.yaw, actor.setup.standoff_m,
                           actor.setup.lateral(shot.foot), PROFILE, deadline, stats, PROFILE.close_speed,
                           contact_ready=contact_ready, toe_offset=track.toe_offset)
        if not aligned:
            stats['lost_tracks'] += 1
            return 'alignment'
        if range_changed(track.xy[1], shot.finish):
            return 'range changed'
        if shot.finish:
            updated = fit_keeper(vision.samples)
            if updated is not None:
                fit = updated
        problem = check_stance(m, track, shot, actor.setup, fit, deadline)
        if problem is None:
            break
        now = sim_time(m)
        if adjustment or now is None or now-track.stamp > PROFILE.blind_s-1.2:
            return problem
        if problem == 'stance drift':
            m.log('[mission 6] correct settled toe offset once')
        elif problem == 'unstable support' and reset_support(m, track, deadline):
            m.log('[mission 6] recheck support after a short step')
        elif problem in ('keeper moved', 'unsettled joints'):
            m.log('[mission 6] recheck launch window at rest')
            problem = check_stance(m, track, shot, actor.setup, fit, deadline)
            if problem:
                return problem
            break
        else:
            return problem
    power = 1.20 if shot.finish else advance_power(track.xy[1])
    stage = 'finish' if shot.finish else 'advance'
    now = sim_time(m)
    if not track.usable(now, m.position(), PROFILE):
        return 'stale stance'
    m.log(f'[mission 6] {stage} {shot.foot} power={power:.3f} ball={track.xy.round(3)} '
          f'target_x={shot.target_x:.2f} age={now-track.stamp:.2f}s')
    sent, recovered = run_motion(m, actor, shot.foot, power, deadline, recover=recover)
    if not sent:
        return 'kick not started'
    stats['swings'] += 1
    stats['recovered'] += int(recovered)
    stats['kicks'].append(dict(stage=stage, foot=shot.foot, power=power, ball=track.xy.tolist(),
                               target_x=shot.target_x, recovered=recovered))
    return None if recovered else 'recovery incomplete'


def range_changed(y, finish):
    # Keep a locked plan near the boundary when independent stationary
    # views disagree by only a few centimetres.
    return y > FINISH_Y+.075 if finish else y < FINISH_Y-.075


def watch_ball(m, vision, deadline):
    """Observe in place. A prediction can rank detections but cannot end play."""
    track = post_shot.MotionTrack()
    m.stop()
    while time.monotonic() < deadline:
        pose, now = m.position(), sim_time(m)
        if pose is None or now is None:
            return None
        item = post_shot.observe(vision, track.predict(now), min(.4, deadline-time.monotonic()))
        if item is None:
            continue
        stamp = m._stamp(vision)
        if track.settled(stamp, item):
            m.log(f'[mission 6] settled RGB-D ball {np.round(item.xyz[:2], 3)} t={stamp:.2f}')
            return item
    return None


def retry_steps(reason):
    if reason in ('no clear crossing', 'keeper moved', 'stance drift', 'unsettled joints',
                  'stale stance', 'kick not started', 'range changed', 'unstable support'):
        # At the foot the ball is out of view. Return directly to a
        # camera-visible stance and measure the next keeper window there.
        return (1.35, .50)
    if reason in ('no stationary pair', 'keeper not located'):
        return (0., .28, .50)
    return (0., .65, .75, .55)


def reacquire(m, vision, yaw, deadline, stats, reason=None, *, finish=False):
    """Start a new visual track even when the previous attempt was aborted."""
    for distance in retry_steps(reason):
        if time.monotonic() > deadline-1.:
            break
        if distance:
            stats['retreat_m'] += m._back_for_view(yaw, deadline, requested=distance)
        end = min(deadline, time.monotonic()+1.45)
        item = watch_ball(m, vision, end) if finish else paired_view(m, vision, None, end)
        if item is not None:
            return item
    # A deflection can send the ball to either side. Bound the scan so that
    # there is time to return to the field overview if it leaves the camera.
    end = min(deadline, time.monotonic()+24.)
    for delta in (.62, -.62, -1.20, 1.20):
        pose = m.position()
        if pose is None or time.monotonic() > end-1.:
            break
        m.navigate(*pose[:2], yaw=yaw+delta, timeout=min(8., end-time.monotonic()), tolerance=.18)
        until = min(end, time.monotonic()+1.4)
        item = watch_ball(m, vision, until) if finish else paired_view(m, vision, None, until)
        if item is not None:
            return item
    return None


def stalled_foot(kicks, item):
    if kicks and item is not None:
        last = kicks[-1]
        if math.dist(item.xyz[:2], last['ball']) < .15:
            return last['foot']
    return None


def wait_for_balance(m, deadline):
    """Do not ask the walking policy to step again after a failed recovery."""
    steady = None
    end = min(deadline, time.monotonic()+6.)
    while time.monotonic() < end:
        m.stop()
        pose = m.position()  # also interrupts the wait on a respawn
        sample = sensors(m, sim_time(m), with_stamp=True)
        if (pose is None or sample is None or not ready_sample(sample[1])
                or not contact.supported(sample[1], contact.attitude(m, sample[1]))):
            steady = None
        else:
            stamp = sample[0]
            if steady is None or stamp < steady:
                steady = stamp
            if stamp-steady >= .30:
                return True
        time.sleep(.025)
    return False


def play(m, deadline):
    remote = None
    try:
        path = m.policies['m6_kick']
        if skill.digest(path) != CHECKSUM:
            return m.fail('M6 kick checkpoint does not match the two-shot calibration')
        actor = skill.Actor(path)
        if os.getenv('HAIC_TEAM_INFERENCE_URL'):
            remote = TeamKick(actor.setup)
            # Check the deployment before walking. Never switch models mid-kick.
            remote.action(np.zeros(skill.OBS, np.float32))
        return play_with_actor(m, deadline, remote or actor)
    except (OSError, ValueError, RuntimeError) as error:
        return m.fail(f'M6 controller stopped: {error}')
    finally:
        if remote is not None:
            remote.client.connection.close()


def play_with_actor(m, deadline, actor):
    vision = SoccerVision(m)
    m._prepare_joints()
    sensors(m, sim_time(m))
    stats = dict(motion_sha256=CHECKSUM, swings=0, recovered=0, retreat_m=0., kicks=[],
                 missed_views=0, lost_tracks=0, blocked={}, ball_observations=[])
    backend = 'team server' if isinstance(actor, TeamKick) else 'local'
    m.log(f'[mission 6] two-shot control, {backend} model {CHECKSUM[:12]}')
    item = m._first_ball(vision, deadline)
    if item is None:
        return m.fail('could not confirm ball in two full RGB-D views')
    confirmed = False
    last_yaw = -math.pi/2
    retry = AlignmentRetry()
    for i in range(min(18, int(os.getenv('HAIC_M6_PRACTICE_ATTEMPTS', '18')))):
        if time.monotonic() >= deadline-5. or item is None:
            break
        ball = np.asarray(item.xyz[:2])
        stats['ball_observations'].append(ball.tolist())
        m.log(f'[mission 6] approach {i+1} observed {ball.round(3)}')
        if ball[1] < 3.05:
            # An ordinary pair during a search could be a post. Require a
            # fresh, stationary panel track before reporting a visual goal.
            item = watch_ball(m, vision, min(deadline, time.monotonic()+3.4))
            if item is None:
                item = reacquire(m, vision, last_yaw, deadline, stats, finish=True)
            if item is None or item.xyz[1] < 3.05:
                confirmed = item is not None and post_shot.in_goal(item.xyz[:2])
                break
            continue
        pose = m.position()
        if pose is None:
            break
        avoid = stalled_foot(stats['kicks'], item)
        blocked = retry.blocked(ball)
        shot = plan(ball, pose, actor.setup, avoid, blocked=blocked)
        if blocked:
            m.log(f'[mission 6] repeated alignment failure, approach with {shot.foot}')
        last_yaw = shot.yaw
        before = stats['swings']
        reason = attempt(m, vision, ball, shot, actor, deadline, stats)
        m.stop()
        if reason:
            stats['blocked'][reason] = stats['blocked'].get(reason, 0)+1
            m.log(f'[mission 6] {reason}')
            if reason == 'recovery incomplete' and not wait_for_balance(m, deadline):
                m.log('[mission 6] no stable posture for retreat')
                break
        swung = stats['swings'] > before
        retry.update(shot.foot, ball, reason, swung)
        item = None
        if swung:
            # A full keeper period allows a stationary ball to reappear.
            budget = 3.4 if shot.finish else 1.45
            item = watch_ball(m, vision, min(deadline, time.monotonic()+budget))
            if item is not None and post_shot.in_goal(item.xyz[:2]):
                stats['ball_observations'].append(list(item.xyz[:2]))
                confirmed = True
                break
        if item is None:
            item = reacquire(m, vision, shot.yaw, deadline, stats, reason,
                             finish=swung and shot.finish)
        if item is None and time.monotonic() < deadline-30.:
            item = m._first_ball(vision, deadline)
    m.stop()
    return m.result(visually_confirmed_goal=confirmed, **stats)
