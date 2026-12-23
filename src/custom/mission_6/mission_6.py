#!/usr/bin/env python3
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import time

import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.common import AutonomousMission
from custom import skill_window
from custom.sensor_walk import SKILL_GAINS, SKILL_TARGETS, release_skill
from custom.mission_6 import kick
from custom.mission_6.goal_timing import keeper_x, fit_keeper, choose
from custom.perception import RGBDPerception, sensing_retreat_distance
from mission_api import MissionResult, run_standalone

GOAL = np.array([9.25, 1.25], dtype=float)


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def segment_distance(point, start, end) -> float:
    point, start, end = (np.asarray(p, dtype=float)[:2] for p in (point, start, end))
    delta = end-start
    fraction = float(np.clip(np.dot(point-start, delta)/max(np.dot(delta, delta), 1e-9), 0, 1))
    return float(np.linalg.norm(point-(start+fraction*delta)))


class Reacquire(Exception):
    """The simulator has re-spawned the robot and randomized the ball."""


def full_ball(item):
    if item is None:
        return False
    x,y,w,h = item.detection.bbox
    return x > 1 and y > 1 and x+w < 638 and y+h < 478


def same_ball(previous, current, dt):
    return (0 < dt <= 1.0 and full_ball(previous) and full_ball(current)
            and math.dist(previous.xyz[:2],current.xyz[:2]) <= .15)


def push_parameters(ball, heading):
    """Limit pelvis follow-through as the path approaches the goalkeeper lane."""
    direction = np.array([math.cos(heading), math.sin(heading)])
    finish = ball[1] < 4.15 and direction[1] < 0.
    extension = .65
    if direction[1] < 0.:
        extension = min(extension, (ball[1]-3.34)/-direction[1])
    return ball + direction*extension, (.40 if finish else .25)


class GoalVision(RGBDPerception):
    def __init__(self, mission):
        super().__init__(mission)
        self.samples = []

    def _transform(self,frame):
        T=super()._transform(frame)
        if T is None: return None
        x=keeper_x(frame.rgb,frame.depth,frame.intrinsic,T)
        if x is not None:
            t=frame.stamp.sec+frame.stamp.nanosec*1e-9
            self.samples = [(s,v) for s,v in self.samples[-19:] if 0<t-s<120.]
            self.samples.append((t,x))
        return T

    def learn_timing(self,deadline):
        end=min(deadline,time.monotonic()+7.)
        while True:
            self.mission.position()
            weights=fit_keeper(self.samples)
            if weights is not None or time.monotonic()>=end:
                return weights
            frame=self.frame(timeout=.55,fresh=True)
            if frame is not None:
                self._transform(frame)


def sim_time(mission):
    from rosgraph_msgs.msg import Clock
    clock=mission.latest("/clock",Clock,timeout=.18)
    if clock is None: return None
    return clock.clock.sec + clock.clock.nanosec * 1e-9


class Mission6(AutonomousMission):
    MISSION = 6

    def position(self):
        # The shared navigation and drive loops read position at every iteration.
        # Abort the whole old plan, including look-around and recovery targets.
        if self.respawns != getattr(self, '_generation', self.respawns):
            raise Reacquire
        return super().position()

    def _confirm(self, vision, item, deadline=math.inf):
        self.stop()
        last = self._stamp(vision)
        until = min(deadline, time.monotonic()+3.5)
        while time.monotonic() < until:
            self.position()
            other = vision.ball(item.xyz,timeout=.55)
            if not full_ball(other):
                continue
            stamp = self._stamp(vision)
            if same_ball(item,other,stamp-last):
                self.log(f"[mission 6] two full views at {last:.3f}, {stamp:.3f}")
                return other
            item,last = other,stamp
        return None

    @staticmethod
    def _stamp(vision):
        sec,nsec=vision._last_stamp
        return sec+nsec*1.e-9

    def _first_ball(self,vision,deadline):
        # Look into the field from the back edge. No randomized object coordinates.
        views = [(9.35,9.52,-math.pi/2,(-.76,.82)), (11.75,9.40,-2.25,(-.62,.84)),
                 (7.12,9.48,-1.,(-.85,.55))]
        # Check both back corners before entering the field. A close ball
        # can be below the camera in the centre but visible from the side.
        views.insert(1 if os.getenv('HAIC_M6_MOTION') else len(views),
                     (6.55,6.85,-.93,(-.55,.55)))
        for x,y,yaw,turns in views:
            if time.monotonic()>=deadline: break
            if not self.navigate(x,y,yaw=yaw,timeout=min(55,deadline-time.monotonic()),tolerance=.16):
                continue
            for angle in (0.,*turns):
                end=min(deadline,time.monotonic()+(2.0 if angle==0 else 9.))
                try:
                    while time.monotonic()<end:
                        pose=self.position()
                        if pose is None:
                            self.stop()
                            time.sleep(.08)
                            continue
                        err=wrap_angle(yaw+angle-pose[2])
                        if abs(err)>.09:
                            self.cmd_vel(0.,0.,math.copysign(min(.32,max(.15,abs(err))),err))
                        else:
                            self.stop()
                        seen=vision.ball(timeout=.14)
                        if seen is not None:
                            self.stop()
                            self.log(f"[mission 6] candidate t={self._stamp(vision):.3f} full={full_ball(seen)}")
                            seen=self._center_candidate(vision,seen,deadline)
                            if full_ball(seen):
                                agreed=self._confirm(vision,seen,deadline)
                                if agreed is not None: return agreed
                                if math.dist(pose[:2],seen.xyz[:2]) < 1.65:
                                    # The head pitches up at rest. Recover the full
                                    # close-up before committing to a new viewpoint.
                                    heading=math.atan2(seen.xyz[1]-pose[1],seen.xyz[0]-pose[0])
                                    if self._back_for_view(heading,deadline,requested=.38) > .10:
                                        fresh=vision.ball(seen.xyz,timeout=.55)
                                        if full_ball(fresh):
                                            agreed=self._confirm(vision,fresh,deadline)
                                            if agreed is not None: return agreed
                        if angle and abs(err)<=.09: break
                finally:
                    self.stop()
        return None

    def _center_candidate(self, vision: RGBDPerception, item, deadline=math.inf):
        left, top, width, height = item.detection.bbox
        if left > 1 and left+width < 638 and top>1 and top+height<478:
            return item
        # Partial edge observations guide a camera turn only. Never push from
        # a sliver that could instead be a clipped goal post or other object.
        pose = self.position()
        if pose is None:
            return None
        heading = math.atan2(item.xyz[1]-pose[1], item.xyz[0]-pose[0])
        if top<=1 or top+height>=478:
            # Yaw cannot recover vertical clipping. Change the viewing distance
            # within the public field clearance before taking another image.
            distance = math.dist(pose[:2],item.xyz[:2])
            step = .55 if top<=1 else -.55
            point = np.asarray(pose[:2])+step*np.array([math.cos(heading),math.sin(heading)])
            point[0] = np.clip(point[0],6.05,12.35)
            point[1] = np.clip(point[1],1.60,9.70)
            if not self.navigate(*point,yaw=heading,timeout=min(14.,deadline-time.monotonic()),tolerance=.15):
                return None
            pose = self.position()
            if pose is None:return None
        if not self.navigate(pose[0], pose[1], yaw=heading, timeout=min(18.,deadline-time.monotonic()), tolerance=.15):
            return None
        for _ in range(3):
            if time.monotonic() >= deadline:
                break
            centered = vision.ball(item.xyz, timeout=min(1.5,deadline-time.monotonic()))
            if centered is not None:
                left, top, width, height = centered.detection.bbox
                if left > 1 and left+width < 638 and top>1 and top+height<478:
                    return centered
            time.sleep(.15)
        return None

    def _find_ball(self, vision: RGBDPerception, expected=None, *, search: bool = False, center: bool = True):
        item = vision.ball(expected, timeout=2.5)
        if item is not None:
            if center:
                item = self._center_candidate(vision, item)
            else:
                left, top, width, height = item.detection.bbox
                if left <= 1 or left+width >= 638 or top <= 1 or top+height >= 478:
                    item = None
            if item is not None:
                return item
        if not search:
            return None
        pose = self.position()
        if pose is None:
            return None
        x, y, original_yaw = pose
        for delta in (0.6, -0.6, 1.2, -1.2, 2.0, -2.0, math.pi):
            if not self.navigate(x, y, yaw=original_yaw+delta, timeout=14, tolerance=0.15):
                continue
            item = vision.ball(expected, timeout=1.4)
            if item is not None:
                item = self._center_candidate(vision, item)
                if item is not None:
                    return item
        return None

    def _approach_behind(self, ball: np.ndarray, heading: float, timeout: float,
                         standoff: float = .80, view_tolerance: float = .10) -> bool:
        deadline = time.monotonic()+timeout
        direction = np.array([math.cos(heading), math.sin(heading)])
        behind = ball - direction*standoff
        # Stay inside the field and never try to approach from beyond a wall.
        behind[0] = np.clip(behind[0], 6.05, 12.35)
        behind[1] = np.clip(behind[1], 2.0, 9.70)
        pose = self.position()
        if pose is None:
            return False
        current = np.asarray(pose[:2])
        if segment_distance(ball, current, behind) < 0.55:
            side = np.array([-direction[1], direction[0]])
            alternatives = [ball+side*1.05-direction*0.65, ball-side*1.05-direction*0.65]
            alternatives = [p for p in alternatives if 6.05 <= p[0] <= 12.3 and 2.0 <= p[1] <= 9.7]
            if not alternatives:
                return False
            around = min(alternatives, key=lambda p: float(np.linalg.norm(current-p)))
            if not self.navigate(float(around[0]), float(around[1]), timeout=timeout, tolerance=0.18):
                return False
        return self.navigate(float(behind[0]), float(behind[1]), yaw=heading,
                             timeout=deadline-time.monotonic(), tolerance=view_tolerance)

    def _set_for_kick(self, ball, heading, deadline, alternate=False):
        """Close the last 40 cm using the most recent stationary-ball observation."""
        start=self.position()
        if start is None:
            return None
        options=['left','right']
        options.sort(key=lambda side: abs(kick.stance_error(ball,start,heading,side)[1]))
        foot=options[int(alternate)]
        end=min(deadline,time.monotonic()+7.)
        try:
            while time.monotonic()<end:
                pose=self.position()
                if pose is None or pose[1]<3.37 or time.monotonic()-self._localization_wall>.38:
                    return None
                x,y,a=kick.stance_error(ball,pose,heading,foot)
                if abs(a)>.32 or x<-.07 or abs(y)>.32:
                    return None
                if abs(x)<.024 and abs(y)<.011 and abs(a)<.028:
                    break
                # The previous approach stopped at +4.5 cm even though
                # the launch gate requires <=4 cm, leaving little braking margin.
                vx=np.clip(.85*x,-.06,.16) if abs(y)<.055 and abs(a)<.10 else 0.
                self.cmd_vel(float(vx),float(np.clip(1.7*y,-.11,.11)),float(np.clip(1.3*a,-.20,.20)))
                time.sleep(.04)
        finally:
            self.stop()
        time.sleep(.65)
        return foot if self._kick_ready(ball,heading,foot) else None

    def _kick_ready(self,ball,heading,foot):
        current=self.position()
        if current is None or current[1]<3.35 or time.monotonic()-self._localization_wall>.38:
            return False
        error=kick.stance_error(ball,current,heading,foot)
        self.log(f'[mission 6] {foot} swing stance error {error.round(3)}')
        return kick.ready(error)

    def _prepare_joints(self):
        from sensor_msgs.msg import JointState
        if not hasattr(self,'_kick_commands'):
            self._joint_type=JointState
            self._kick_commands=self.create_publisher(JointState,SKILL_TARGETS,1)
            self._kick_gains=self.create_publisher(JointState,SKILL_GAINS,1)
            self._kick_trajectory=self.create_publisher(skill_window.JointTrajectory,skill_window.TOPIC,1)

    def _swing(self,foot,power,deadline):
        """Joint targets for the challenge simulator. Command gaps release walking control."""
        if not self._kick_commands.get_subscription_count() or not self._kick_gains.get_subscription_count():
            return False
        start=sim_time(self)
        if start is None or time.monotonic()+2.>deadline:return False
        gains=self._joint_type(name=list(kick.NAMES),position=kick.KP,velocity=kick.KD)
        self._kick_gains.publish(gains)
        previous=-.01
        last=time.monotonic()
        sent=False
        try:
            while time.monotonic()<deadline:
                if self._generation!=self.respawns:raise Reacquire
                now=sim_time(self)
                if now is None or time.monotonic()-last>.25:break
                elapsed=now-start
                if elapsed<0 or elapsed-previous>.065:break
                if elapsed-previous<.008:
                    time.sleep(.002)
                    continue
                if elapsed<.09:self._kick_gains.publish(gains)
                self._kick_commands.publish(self._joint_type(name=list(kick.NAMES),
                                           position=kick.pose(elapsed,foot,power).tolist()))
                previous,last,sent=elapsed,time.monotonic(),True
                if elapsed>=kick.DURATION:
                    self.log(f'[mission 6] completed {foot} swing, power {power:.2f}')
                    return True
        finally:
            if sent and self._generation==self.respawns:
                self._kick_commands.publish(self._joint_type(name=list(kick.NAMES),position=kick.REST.tolist()))
                time.sleep(.32)
            self.stop()
        self.log('[mission 6] swing interrupted, re-observe before another command')
        return sent

    def _push(self, ball: np.ndarray, heading: float, deadline: float) -> None:
        """Short contact sequence using measured pelvis pose, never teleporting the ball."""
        origin = self.position()
        if origin is None:
            return
        direction = np.array([math.cos(heading), math.sin(heading)])
        lateral = np.array([-direction[1], direction[0]])
        # Move through the measured ball point far enough for the feet to contact it.
        target,speed = push_parameters(ball,heading)
        self.log(f"[mission 6] contact target {target.round(3).tolist()} speed={speed:.2f}")
        # Position terminates the push normally; the generous wall bound tolerates
        # rendering/recording frame drops without assuming real-time physics.
        end = min(deadline, time.monotonic()+30.0)
        # Position updates can trail the last step. Limit the close approach
        # independently by command duration and stop on stale scans.
        if speed>.3:
            budget=max(0.,(origin[1]-3.34)/max(.35,-direction[1]))
            end=min(end,time.monotonic()+budget/speed+.12)
        try:
            while time.monotonic() < end:
                pose = self.position()
                if pose is None:
                    break
                xy, yaw = np.array(pose[:2]), pose[2]
                remaining = float(np.dot(target-xy, direction))
                if remaining < .055 or xy[1] < 3.35:
                    break
                yaw_error = wrap_angle(heading-yaw)
                cross_error = float(np.dot(ball-xy, lateral))
                forward = speed if abs(yaw_error) < 0.35 else 0.06
                if speed>.3 and time.monotonic()-self._localization_wall>.38:
                    break
                # Transform desired world correction into the robot's body frame.
                world_velocity = direction*forward + lateral*np.clip(cross_error*0.7, -0.10, 0.10)
                vx = math.cos(yaw)*world_velocity[0] + math.sin(yaw)*world_velocity[1]
                vy = -math.sin(yaw)*world_velocity[0] + math.cos(yaw)*world_velocity[1]
                if speed>.3:
                    self.cmd_vel(float(vx), float(vy), float(np.clip(yaw_error*1.1, -.35, .35)))
                    time.sleep(.05)
                else:
                    self.drive(float(vx), float(vy), float(np.clip(yaw_error*1.1, -.35, .35)), .20)
        finally:
            self.stop()

    def _back_for_view(self, heading: float, deadline: float, requested: float = 2.) -> float:
        """Recover near-foot visibility before any turn can accidentally kick the ball."""
        pose = self.position()
        if pose is None:
            return 0.0
        origin = np.asarray(pose[:2])
        distance = sensing_retreat_distance(origin, heading, requested=requested)
        if distance < .10:
            self.log("[mission 6] backward sensing clearance unavailable")
            return 0.0
        backwards = -np.array([math.cos(heading), math.sin(heading)])
        end = min(deadline, time.monotonic()+16.0)
        traveled = 0.0
        self.log(f"[mission 6] back away {distance:.2f} m before looking for the ball")
        try:
            while time.monotonic() < end:
                pose = self.position()
                if pose is None:
                    break
                xy, yaw = np.asarray(pose[:2]), pose[2]
                traveled = float(np.dot(xy-origin, backwards))
                if traveled >= distance-.05:
                    break
                # Stop on an unexpected lateral drift towards either wall.
                if not (5.9 <= xy[0] <= 12.5 and 1.45 <= xy[1] <= 10.0):
                    break
                remaining = distance-traveled
                velocity = backwards*min(.20, max(.12, remaining*.65))
                vx = math.cos(yaw)*velocity[0]+math.sin(yaw)*velocity[1]
                vy = -math.sin(yaw)*velocity[0]+math.cos(yaw)*velocity[1]
                error = wrap_angle(heading-yaw)
                self.cmd_vel(float(vx), float(np.clip(vy, -.07, .07)),
                             float(np.clip(error*1.2, -.28, .28)))
                time.sleep(.05)
        finally:
            self.stop()
        return max(0.0, traveled)

    def run(self) -> MissionResult:
        self.begin(6)
        deadline = time.monotonic()+360.
        try:
            for attempt in range(2):
                self._generation=self.respawns
                try:
                    return self._play(deadline)
                except Reacquire:
                    self.stop()
                    self.log("[mission 6] respawn, dropping all previous estimates")
                    self._localization = None
                    if not self.wait_for_restart(min(deadline-35., time.monotonic()+12.)):
                        return self.fail("No stable sensor readings after respawn")
            return self.fail("respawn recovery budget exhausted")
        finally:
            self.stop()
            if hasattr(self, '_kick_gains'):
                release_skill(self._kick_gains)

    def _play(self,deadline):
        selection = os.getenv('HAIC_M6_STRIKE')
        use_default = (selection is None and not os.getenv('HAIC_M6_MOTION')
                       and 'HAIC_M6_KICK' not in os.environ)
        if use_default and getattr(self.policies.get('m6_kick'), 'name', None) == 'entry_strike.npz':
            # Standalone runs use the same local actor as the web planner.
            selection = 'entry'
        if selection == 'entry':
            from custom.mission_6.entry_match import play
            return play(self, deadline)
        if os.getenv('HAIC_M6_STRIKE') == 'field':
            from custom.mission_6.field_match import play
            return play(self, deadline)
        if os.getenv('HAIC_M6_STRIKE') == '1':
            from custom.mission_6.strike_match import play
            return play(self, deadline)
        # Explicit overrides keep the earlier training and replay tools usable.
        if not os.getenv('HAIC_M6_MOTION') and 'HAIC_M6_KICK' not in os.environ:
            from custom.mission_6.two_shot import play
            return play(self, deadline)
        vision = GoalVision(self)
        item = self._first_ball(vision,deadline)
        if item is None:
            return self.fail("could not confirm ball in two full RGB-D views")
        ball = np.asarray(item.xyz[:2])
        motion_path = os.getenv('HAIC_M6_MOTION')
        if motion_path:
            from custom.mission_6.match_policy import play
            return play(self, vision, item, deadline, motion_path, os.environ['HAIC_M6_STRATEGY'])
        observed = [ball.tolist()]
        stalls=0
        use_swing=os.getenv('HAIC_M6_KICK','1')=='1'
        if use_swing:self._prepare_joints()
        for attempt in range(20):
            if time.monotonic() >= deadline:
                break
            self.log(f"[mission 6] sensed ball ({ball[0]:.2f}, {ball[1]:.2f}), push {attempt+1}")
            if 7.02 <= ball[0] <= 11.48 and 0.72 <= ball[1] <= 1.88:
                self.stop()
                time.sleep(1.25)
                confirmation = self._find_ball(vision, ball)
                if confirmation is None:
                    # The first image is insufficient evidence of a settled goal.
                    # Back away once to recover a view below the camera horizon.
                    pose = self.position()
                    if pose is not None:
                        self._back_for_view(pose[2], deadline)
                    confirmation = self._find_ball(vision, ball, search=False)
                    if confirmation is None:
                        confirmation = self._find_ball(vision, ball, search=True)
                if confirmation is None:
                    return self.result(ball_observations=observed, pushes=attempt,
                                       visually_confirmed_goal=False,
                                       note="goal observation could not be confirmed in a fresh frame; referee determines outcome")
                previous = ball.copy()
                ball = np.asarray(confirmation.xyz[:2])
                observed.append(ball.tolist())
                if not (7.02 <= ball[0] <= 11.48 and 0.72 <= ball[1] <= 1.88):
                    continue
                if np.linalg.norm(ball-previous) > .12:
                    continue  # wait for a rolling ball to settle before ending
                return self.result(ball_observations=observed, pushes=attempt,
                                   visually_confirmed_goal=True,
                                   note="ball observed stationary inside the goal in two distinct fresh RGB-D frames")
            if ball[1]<3.04:
                return self.result(ball_observations=observed, note="ball in keeper lane; stop before entering")
            aim=GOAL.copy()
            fit=None
            finishing=ball[1]<4.15 or (use_swing and ball[1]<=5.90)
            if finishing:
                self.stop()
                fit=vision.learn_timing(deadline)
                now=sim_time(self)
                self.log(f"[mission 6] keeper samples={len(vision.samples)}, fit={fit}")
                if fit is not None and now is not None:
                    selection=choose(fit,ball,now,1.5)
                    if selection is not None:
                        aim[0]=selection[0]
            delta = aim-ball
            heading = math.atan2(delta[1], delta[0])
            stationary=None
            if use_swing and finishing and fit is not None:
                seen=self._find_ball(vision,ball,center=False)
                if full_ball(seen):
                    stationary=self._confirm(vision,seen)
                    if stationary is not None:
                        new_ball=np.asarray(stationary.xyz[:2])
                        if np.linalg.norm(new_ball-ball)>.05:
                            ball=new_ball
                            continue
                        ball=new_ball
                        heading=math.atan2(*(aim-ball)[::-1])
            if not self._approach_behind(ball, heading, min(45, max(2, deadline-time.monotonic()))):
                break
            # A close ball can be below the camera at this 0.8 m stance.
            # Keep the last complete observation instead of changing the
            # carefully aligned approach for a truncated near-foot image.
            measured = self._find_ball(vision, ball, center=False)
            if measured is not None:
                actual = np.asarray(measured.xyz[:2])
                if np.linalg.norm(actual-ball) > 0.30:
                    ball = actual
                    observed.append(ball.tolist())
                    continue
                ball = actual
            # A fresh second view is required before committing to the close approach.
            foot=None
            delta=aim-ball
            distance_to_net=float(np.linalg.norm(delta))
            power=kick.strength(distance_to_net)
            heading=math.atan2(delta[1],delta[0])
            if (use_swing and finishing and distance_to_net<=5.0 and fit is not None
                    and (full_ball(measured) or stationary is not None)):
                confirmed=self._confirm(vision,measured) if full_ball(measured) else stationary
                if confirmed is not None:
                    new_ball=np.array(confirmed.xyz[:2])
                    if np.linalg.norm(new_ball-ball)>.05:
                        ball=new_ball
                        continue
                    ball=new_ball
                    delta=aim-ball
                    heading=math.atan2(delta[1],delta[0])
                    power=kick.strength(float(np.linalg.norm(delta)))
                    foot=self._set_for_kick(ball,heading,deadline,alternate=stalls>=2)
            if fit is not None:
                pose=self.position()
                now=sim_time(self)
                if pose is None or now is None: break
                distance = math.dist(ball,pose[:2])
                travel=.25+max(.0,distance-.25)/.40+max(0.,ball[1]-2.60)/2.
                if foot is not None:
                    crossing=max(0.,ball[1]-2.60)/max(.4,-math.sin(heading))
                    travel=.35+kick.flight_to_keeper(crossing,power)
                target,delay,gap=choose(fit,ball,now,travel,float(aim[0]))
                self.log(f"[mission 6] goal x={target:.2f} wait={delay:.2f} travel={travel:.2f} clearance={gap:.2f}")
                if gap<0.:
                    return self.result(ball_observations=observed,note="no open shot identified")
                expires=min(deadline,time.monotonic()+4.)
                while time.monotonic()<expires:
                    self.position()
                    current=sim_time(self)
                    if current is None: return self.fail("clock unavailable while preparing contact")
                    if current>=now+delay: break
                    time.sleep(.025)
            if ball[1]<3.04:
                return self.result(ball_observations=observed,note="contact would enter goalkeeper lane")
            if time.monotonic()>=deadline:break
            kicked=False
            if foot is not None:
                if not self._kick_ready(ball,heading,foot) or not self._swing(foot,power,deadline):
                    self.log('[mission 6] kick unavailable, withdrawing for a fresh estimate')
                else:
                    kicked=True
            elif stalls<2:
                self._push(ball, heading, deadline)
            else:
                self.log('[mission 6] two short moves, resetting approach and switching foot')
                if stalls>=3:
                    break
            self.log(f"[mission 6] stopped at {self.position()}")
            if kicked:
                # Let the walking policy settle and follow the ball from a stationary pose.
                # Immediately commanding reverse with residual angular momentum risks a fall.
                self.stop()
                settle=min(deadline,time.monotonic()+5.)
                seen=None
                while time.monotonic()<settle:
                    self.position()
                    sample=vision.ball(aim,timeout=.42)
                    if full_ball(sample):
                        seen=sample
                        self.log(f'[mission 6] post-kick view {np.round(sample.xyz,2)}')
                    time.sleep(.08)
                if seen is not None:
                    checked=self._confirm(vision,seen)
                    if checked is not None:
                        updated=np.array(checked.xyz[:2])
                        stalls=stalls+1 if np.linalg.norm(updated-ball)<.10 else 0
                        ball=updated
                        observed.append(ball.tolist())
                        continue
                if self.position() is None:
                    return self.result(ball_observations=observed,note="locating robot after kick, referee determines result")
            # At contact distance the ball lies below the camera. Reverse
            # first, preserving the push heading, before any in-place scan.
            self._back_for_view(heading, deadline)
            time.sleep(0.25)
            measured = self._find_ball(vision, ball, search=False)
            if measured is None:
                measured = self._find_ball(vision, ball, search=True)
            if measured is None:
                break
            later = np.asarray(measured.xyz[:2])
            moved=float(np.linalg.norm(later-ball))
            stalls=stalls+1 if moved<.10 else 0
            self.log(f'[mission 6] observed movement={moved:.3f} m, stalled attempts={stalls}')
            ball=later
            observed.append(ball.tolist())
        return self.result(ball_observations=observed,
                           note="push/reacquisition budget exhausted; referee determines outcome")


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission6))
