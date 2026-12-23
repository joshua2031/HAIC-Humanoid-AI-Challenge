"""One-touch M6 control using measured RGB-D, IMU, joint states and localization."""
from pathlib import Path
from dataclasses import replace
import math
import os
import time
import numpy as np
from custom.mission_6 import contact, strike_match as direct, two_shot as game
from custom.mission_6.field_vision import BallModel,keeper_fit,keeper_at,aim,backward_lean
from custom.mission_6.match_policy import sensors,body_error,close_in
from custom.mission_6.mission_6 import full_ball,sim_time,wrap_angle,segment_distance
from custom.mission_6.strike import Strike

HERE=Path(__file__).resolve().parent
# Only after consecutive views of a stationary ball. Stop on disagreement, stale
# localization or a possible touch. Never propagate a track through a kick.
PROFILE=replace(game.PROFILE,blind_s=7.6,blind_travel_m=1.08)

class Vision(game.SoccerVision):
    def __init__(self,m):
        super().__init__(m)
        self.model=BallModel(HERE/'field_ball.npz')
        self.history=[]
        self.frames=self.partial=0
        self.active=None

    def _transform(self,frame):
        T=super()._transform(frame)
        t=self.mission._stamp(self)
        if self.samples and self.samples[-1][0]==t:
            if self.history and t<self.history[-1][0]: self.history.clear()
            if not self.history or t>self.history[-1][0]:
                self.history=(self.history+[self.samples[-1]])[-100:]
        return T

    def ball(self,expected=None,timeout=2.):
        frame=self.frame(timeout,fresh=True)
        if frame is None:return None
        T=self._transform(frame)
        if T is None:return None
        self.frames+=1
        item=self.model.detect(frame,T,expected)
        if item is not None and not full_ball(item):
            self.partial+=1
            # A single partial sphere can only update a confirmed track.
            x,y,w,h=item.detection.bbox
            if (self.active is not None and y+h>=478 and h>=.52*w
                    and item.detection.confidence>.88 and math.dist(item.xyz[:2],self.active.xy)<.065):
                pose=self.mission.position()
                if pose is not None:self.active.refresh(item.xyz[:2],self.mission._stamp(self),pose)
        return item

    def fit(self,deadline,seconds):
        end=min(deadline,time.monotonic()+seconds)
        while True:
            now=sim_time(self.mission)
            fit=keeper_fit(self.history,now)
            if fit is not None or time.monotonic()>=end:return fit
            self.mission.position()
            frame=self.frame(timeout=.19,fresh=True)
            if frame is not None:self._transform(frame)

class Lock(game.StationaryBall):
    def refresh(self,xy,stamp,pose):
        if stamp<=self.stamp:return True
        if not np.isfinite(xy).all():return False
        if math.dist(self.xy,xy)>.13:
            # A frame during a step may use the previous TF. A second distinct
            # disagreement invalidates the entire approach.
            prev=getattr(self,'suspect',None)
            self.suspect=stamp
            return prev is None or stamp-prev>.65
        self.suspect=None
        self.xy+=.16*(np.asarray(xy)-self.xy)
        self.pose=np.asarray(pose[:2],float)
        self.stamp=stamp
        return True

def usable_view(seen):
    if full_ball(seen):return True
    if seen is None:return False
    x,y,w,h=seen.detection.bbox
    # With an intact horizontal diameter, a large lower-edge crop still
    # constrains the sphere centre. Require consensus across three timestamps.
    return (y+h>=478 and x>2 and x+w<638 and w>=46 and h>=.62*w
            and seen.detection.confidence>=.94 and 7.1<=seen.xyz[0]<=11.4
            and 5.3<=seen.xyz[1]<=8.7)

def pair(m,vision,xy,deadline,seconds=2.,*,stationary=False):
    end=min(deadline,time.monotonic()+seconds)
    frames=[]
    window = 1.25 if stationary else .72
    while time.monotonic()<end:
        pose=m.position()
        seen=vision.ball(xy,timeout=.14)
        if not usable_view(seen) or pose is None: continue
        stamp=m._stamp(vision)
        if stationary:
            now = sim_time(m)
            if (now is None or not 0 <= now-stamp <= .42
                    or time.monotonic()-m._localization_wall > .38):
                continue
            if frames and stamp <= frames[-1][0]:
                continue
        point=np.asarray(seen.xyz[:2],float)
        if xy is not None and math.dist(point,xy)>.22:continue
        frames=[(s,q) for s,q in frames if 0<stamp-s<window and math.dist(point,q)<.09]
        frames.append((stamp,point))
        if len(frames)>=3 and stamp-frames[0][0]>=.17:
            return Lock(np.median([q for s,q in frames],axis=0),stamp,pose)
    return None

def initial_track(m,vision,deadline):
    # Scan the near and far edges without walking into the ball. Search
    # the opposite corner only if turning from the first position fails.
    for x,y,yaw in [(9.35,9.69,-math.pi/2),(11.70,9.50,-2.23),(7.15,9.52,-.98)]:
        if time.monotonic()>deadline-8:break
        if not m.navigate(x,y,yaw=yaw,timeout=min(55.,deadline-time.monotonic()),tolerance=.15):
            # Already on the observation strip? Turn here before walking again.
            m.stop()
            pose=m.position()
            if (pose is None or time.monotonic()-m._localization_wall>.38
                    or not (6.25<pose[0]<12.22 and 9.18<pose[1]<9.93)):
                continue
            yaw=math.atan2(7.-pose[1],9.25-pose[0])
            m.log('[mission 6] scan from current rear position')
        for turn in (0.,-.84,.89):
            end=min(deadline,time.monotonic()+(1.7 if not turn else 8.))
            try:
                while time.monotonic()<end:
                    pose=m.position()
                    if pose is None:
                        m.stop()
                        time.sleep(.06)
                        continue
                    err=wrap_angle(yaw+turn-pose[2])
                    if abs(err)>.08:m.cmd_vel(0.,0.,float(np.clip(err,-.35,.35)))
                    else:m.stop()
                    seen=vision.ball(timeout=.13)
                    if seen is not None and 5.3<seen.xyz[1]<8.7:
                        m.stop()
                        if not usable_view(seen):
                            u,v,w,h=seen.detection.bbox
                            if u<=2 or u+w>=638:
                                bearing=math.atan2(seen.xyz[1]-pose[1],seen.xyz[0]-pose[0])
                                m.navigate(*pose[:2],yaw=bearing,timeout=min(6.,deadline-time.monotonic()),tolerance=.18)
                        lock=pair(m,vision,seen.xyz[:2],deadline,1.25)
                        if lock is not None:return lock
                    if turn and abs(err)<.08:break
            finally:m.stop()
    return None

def align_view(m,track,yaw,lateral,deadline,*,distance=1.88):
    xy=track.xy
    pose=m.position()
    if pose is None:return False
    # Preserve the lateral foot offset even at a wall.
    if direct.can_align(pose,xy,yaw,lateral):return True
    view=direct.rear_view(xy,yaw,lateral,distance=distance)
    limit=min(38.,deadline-time.monotonic())
    if limit<1:return False
    if 6.05<view[0]<12.35 and segment_distance(xy,pose[:2],view)>.55:
        arrived=m.navigate(*view,yaw=yaw,timeout=limit,tolerance=.135)
    else:
        arrived=m._approach_behind(xy,yaw,limit,standoff=1.78,view_tolerance=.14)
    if arrived:return True
    m.stop()
    pose=m.position()
    if (pose is None or time.monotonic()-m._localization_wall>.38
            or not direct.can_align(pose,xy,yaw,lateral)):
        return False
    # A timed-out route cannot authorize a blind approach. Require a completely
    # new visual lock from here; make the original track unusable.
    track.stamp=-math.inf
    m.log('[mission 6] near viewpoint after navigation timeout, confirm in place')
    return True

def ready_offset(error):
    # Limits inside the measured offset sweep. Larger lateral errors increased
    # the number of goalkeeper contacts. Recheck after braking and at launch.
    return bool(np.all(np.abs(error) <= [.041,.032,math.radians(4.3)]))

def ready(m,model,track,yaw,goal,fit,deadline,stats):
    origin=m.position()
    start=sim_time(m)
    if not track.usable(start,origin,PROFILE) or getattr(track,'suspect',None) is not None:
        return 'stale stance'
    trigger=None
    rescheduled=False
    tilt=[]
    first=last=None
    borderline=None
    # Only a stationary wait for the goalkeeper can extend this timer.
    locked=replace(PROFILE,blind_s=PROFILE.blind_s+3.5)
    while time.monotonic()<deadline-5.:
        m.stop()
        now,pose=sim_time(m),m.position()
        if (not track.usable(now,pose,locked if trigger else PROFILE)
                or time.monotonic()-m._localization_wall>.38
                or now-start>4.1):
            return 'stale stance'
        if math.dist(origin[:2],pose[:2])>.055:
            return 'stance drift'
        sample=sensors(m,now,with_stamp=True)
        if sample and game.ready_sample(sample[1]) and contact.supported(sample[1],contact.attitude(m,sample[1])):
            stamp,reading=sample
            if first is None or not 0<=stamp-last<=.12:first=stamp
            if stamp==first:tilt=[]
            if stamp!=last:tilt.append(backward_lean(reading[0],reading[3]))
            last=stamp
            if last-first>=.08:
                rp=contact.attitude(m,reading)
                safe,stride,width=contact.launch_base(reading[0],rp)
                err=body_error(track,pose,yaw,model.setup.standoff_m,model.setup.lateral('left'),foot_frame=True)
                track.toe_offset=contact.alignment_offset(reading[0],'left',rp)
                err[:2]-=track.toe_offset
                # A single localization update can catch a sway during an
                # otherwise stationary wait. Hold for fresh readings, never
                # launch outside the original pose and support thresholds.
                aligned = ready_offset(err)
                if (not aligned or not safe) and not isinstance(model, direct.RemoteEntry):
                    if borderline is None:
                        borderline = now
                    if (now-borderline < .22 and (trigger is None or now < trigger)
                            and abs(stride) < .08 and width >= .198
                            and np.all(np.abs(err) <= [.052,.045,math.radians(5.2)])):
                        time.sleep(.012)
                        continue
                else:
                    borderline = None
                if not aligned:return 'stance drift'
                if not safe:
                    m.log(f'[entry] hold for support stride={stride:.3f} width={width:.3f} '
                          f'error={err.round(3)}')
                    return 'unstable support'
                lean=float(np.median(tilt[-5:]))
                if not np.isfinite(lean) or lean>model.lean_limit:
                    m.log(f'[mission 6] hold for balance: backward lean {lean:.3f} rad')
                    return 'backward lean'
                # Project the actual settled yaw through the calibrated kick,
                # so a small change in foot orientation updates crossing time.
                x,y=track.xy
                bearing=pose[2]+math.radians(model.policy.bias_deg)
                goal=x+(y-1.96)*math.tan(bearing+math.pi/2)
                if not 7.97<=goal<=10.53:return 'stance drift'
                if trigger is None:
                    delay=model.policy.delay(fit,track.xy,goal,now,3.3)
                    if delay is None:return 'no clear crossing'
                    trigger=now+delay
                    wait_started=now
                if isinstance(model, direct.RemoteEntry) and now >= trigger-.20:
                    # Keep the feet still and overlap the first network round trip
                    # with the keeper wait. Re-evaluate the full gate on each pass.
                    if now-trigger > 1.2:
                        return 'server not ready'
                    if now-stamp > .05 or not model.prepare(now, reading):
                        time.sleep(.012)
                        continue
                if now>=trigger:
                    gap=float(model.policy.clearance(fit,track.xy,goal,now))
                    if not np.isfinite(gap):
                        return 'keeper moved'
                    if gap<0:
                        # A slow first reply can miss the planned opening. Stay
                        # stopped and seek at most one other safe instant, inside
                        # the unchanged stance and ball observation limits.
                        remaining = min(start+4., track.stamp+locked.blind_s)-now
                        if (isinstance(model, direct.RemoteEntry) and not rescheduled
                                and now-trigger>.06 and remaining>.25):
                            fresh = model.policy.delay(fit,track.xy,goal,now,remaining)
                            if fresh is not None and 0.<fresh<remaining:
                                rescheduled = True
                                trigger = now+fresh
                                stats['retimed_launch'] = stats.get('retimed_launch',0)+1
                                continue
                        return 'keeper moved'
                    dist=(y-2.6)*math.hypot(goal-x,y-1.96)/(y-1.96)
                    arrival=now+model.policy.travel(dist)
                    stats.update(lean=lean,launch=now,ball=track.xy.tolist(),goal_x=goal,
                        launch_stride=stride,launch_width=width,
                        error=err.tolist(),wait_s=now-wait_started,keeper_now=float(keeper_at(fit,now)),
                        keeper_crossing=float(keeper_at(fit,arrival)),arrival=float(arrival),
                        fit=fit.tolist(),margin_m=gap)
                    m.log(f'[mission 6] field kick xy={track.xy.round(3)} goal={goal:.2f} '
                          f'keeper={keeper_at(fit,now):.2f}->{keeper_at(fit,arrival):.2f} '
                          f'hold={now-wait_started:.2f}s margin={gap:.2f}m err={err.round(3)}')
                    return None
        else:first=last=None
        time.sleep(.012)
    return 'deadline'

def approach(m,model,vision,track,deadline,stats):
    xy=track.xy.copy()
    fit=vision.fit(deadline,2.6)
    goal,yaw=(model.policy.aim(xy) if fit is None else
              aim(model.policy,xy,fit,sim_time(m)+7.))
    lateral=model.setup.lateral('left')
    if not align_view(m,track,yaw,lateral,deadline):return 'navigation',yaw
    m.stop()
    fit=vision.fit(deadline,4.)
    if fit is None:return 'keeper not located',yaw
    refreshed=pair(m,vision,xy,deadline,1.4)
    if refreshed is not None:
        track=refreshed
    elif not track.usable(sim_time(m),m.position(),PROFILE):
        seen=direct.moving_pair(m,vision,xy,yaw,lateral,deadline)
        if seen is None:return 'lost before alignment',yaw
        track=Lock(seen.xyz[:2],m._stamp(vision),m.position())
    if not 5.28<=track.xy[1]<=8.72 or not 7.0<=track.xy[0]<=11.5:return 'out of range',yaw
    vision.active=track
    try:
        for i in range(4):
            if not close_in(m,vision,track,yaw,model.setup.standoff_m,lateral,PROFILE,deadline,
                            stats,PROFILE.close_speed,contact_ready=ready_offset,toe_offset=track.toe_offset):
                return 'alignment',yaw
            update=vision.fit(deadline,0.)
            if update is not None:fit=update
            issue=ready(m,model,track,yaw,goal,fit,deadline,stats)
            if issue is None:return None,yaw
            if i>=3 or not track.usable(sim_time(m),m.position(),PROFILE):break
            if issue in ('unstable support','backward lean'):
                if not game.reset_support(m,track,deadline):break
            elif issue not in ('stance drift','keeper moved'):break
            stats['local_adjustments']+=1
            m.log(f'[mission 6] local correction for {issue}')
        return issue,yaw
    finally:vision.active=None

def play(m,deadline,*,controller=None):
    # Keep the legacy field checkpoint out of the web path. Entry supplies
    # its own local actor even when other missions have a team endpoint.
    if controller is None and os.getenv('HAIC_TEAM_INFERENCE_URL'):
        return m.fail('Web play requires the one-touch controller')
    model=Strike(HERE/'field_strike.npz') if controller is None else controller.model
    with np.load(HERE/'field_guard.npz',allow_pickle=False) as guard:
        model.lean_limit=float(guard['limit'])
    if not .045<model.lean_limit<.085:raise ValueError('invalid posture threshold')
    m._prepare_joints()
    sensors(m,sim_time(m))
    vision=Vision(m) if controller is None else controller.vision
    stats=dict(swings=0,retreat_m=0.,recovered=False,local_adjustments=0,
               approaches=0,blocked={},visually_confirmed_goal=False)
    track=(initial_track(m,vision,deadline) if controller is None else
           controller.find(m,deadline,stats))
    attempt=approach if controller is None else controller.approach
    if track is None:return m.fail('no confirmed RGB-D track')
    stats['found_s']=track.stamp
    # A new view is useful, repeated trips down the same line are not.
    attempts = 3 if controller is not None else 7
    for k in range(attempts):
        if time.monotonic()>=deadline-9.:break
        stats['approaches']+=1
        m.log(f'[mission 6] field approach {k+1} ball={track.xy.round(3)}')
        issue,yaw=attempt(m,model,vision,track,deadline,stats)
        if issue is None:
            sent,recovered=direct.launch(m,model,deadline)
            if sent:
                stats.update(swings=1,recovered=recovered)
                item=game.watch_ball(m,vision,min(deadline,time.monotonic()+4.))
                if item is not None:
                    stats.update(after=list(map(float,item.xyz[:2])),
                                 visually_confirmed_goal=bool(game.post_shot.in_goal(item.xyz[:2])))
                break
            issue='no command'
        m.stop()
        if isinstance(model, direct.RemoteEntry):
            model.cancel_preparation()
        stats['blocked'][issue]=stats['blocked'].get(issue,0)+1
        m.log(f'[mission 6] field retry {issue}')
        if issue=='out of range':break
        if k+1==attempts:break
        prior=track.xy
        if controller is not None:
            # A fresh close view supersedes the doorway cue. After that,
            # never trek back to the search strip on an alignment problem.
            close = 'near_ball' in stats
            prior = np.asarray(stats.get('near_ball', prior))
            track=controller.reacquire(m, prior, yaw, deadline, stats)
            if track is None and not close:
                track=initial_track(m,vision,deadline)
            if track is None:
                stats['lost_local_view'] = close
                break
            continue
        track=pair(m,vision,prior,deadline,.85)
        pose=m.position()
        if track is None and (pose is None or time.monotonic()-m._localization_wall>.38):
            # Do not initiate a reverse move on a missing localization update.
            m.stop()
            track=pair(m,vision,prior,deadline,1.4)
            pose=m.position()
            if track is None and (pose is None or time.monotonic()-m._localization_wall>.38):
                break
        if track is None and math.dist(pose[:2],prior)>1.30:
            # Retreat would increase an already adequate viewing distance.
            heading=math.atan2(prior[1]-pose[1],prior[0]-pose[0])
            if time.monotonic()<deadline-8. and abs(wrap_angle(heading-pose[2]))>.13:
                m.navigate(*pose[:2],yaw=heading,timeout=6.,tolerance=.18)
            track=pair(m,vision,prior,deadline,2.)
            if track is None:track=initial_track(m,vision,deadline)
            if track is None:break
            continue
        for step in (.63,.42,.33):
            if track is not None or time.monotonic()>deadline-8:break
            moved=m._back_for_view(yaw,deadline,requested=step)
            stats['retreat_m']+=moved
            track=pair(m,vision,None,deadline,1.05)
            if moved<.06:break
        if track is None:
            # A fresh search, never reuse the previous coordinates after losing a track.
            track=initial_track(m,vision,deadline)
            if track is None:break
    m.stop()
    lidar_samples = len(getattr(vision, 'lidar_history', ()))
    stats.update(cameras=vision.frames, partial=vision.partial,
                 keeper_samples=len(vision.history)+lidar_samples,
                 keeper_lidar_samples=lidar_samples)
    m.log(f'[mission 6] field result {stats}')
    return m.result(**stats)
