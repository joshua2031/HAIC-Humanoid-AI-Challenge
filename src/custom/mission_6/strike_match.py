"""Opt-in one-shot run. Only ROS sensor, clock and localization messages are observed."""
from dataclasses import replace
from pathlib import Path
import math
import os
import time

import numpy as np
from sensor_msgs.msg import JointState

from custom.mission_6 import contact, drive, kick, two_shot as game
from custom.mission_6.goal_timing import fit_keeper
from custom.mission_6.match_policy import balanced, body_error, close_in, paired_view, sensors
from custom.mission_6.mission_6 import sim_time, segment_distance, same_ball, full_ball
from custom.mission_6.strike import Strike
from custom.mission_6.remote_entry import RemoteEntry
from custom.sensor_walk import PERIOD, mark_skill_end
from custom import skill_window

CHECKPOINT = Path(__file__).with_name('strike_v1215b.npz')


def launch(m, model, deadline):
    """One stream of whole-body targets. A partial stream also uses the one-shot budget."""
    if not m._kick_commands.get_subscription_count() or not m._kick_gains.get_subscription_count():
        return False,False
    start=sim_time(m)
    if start is None or not balanced(sensors(m,start)):
        return False,False
    gains=JointState(name=list(kick.NAMES),position=kick.KP,velocity=kick.KD)
    sent=False
    completed_at=None
    last=-.020
    last_observation = -math.inf
    ticks=[]
    stream = model.take_swing(start) if isinstance(model, RemoteEntry) else None
    trajectory_pub = getattr(m, '_kick_trajectory', None)
    preview = (isinstance(model, Strike) and trajectory_pub is not None
               and trajectory_pub.get_subscription_count() > 0)
    support = None
    last_send_wall = time.monotonic()
    try:
        timeout=min(deadline,time.monotonic()+5.)
        while time.monotonic()<timeout:
            if m.position() is None:
                break
            now=sim_time(m)
            if now is None:
                break
            t=now-start
            if t<0 or t-last > (skill_window.SAMPLE_LIMIT if preview and sent else .10):
                break
            if t-last<.019:
                time.sleep(.002)
                continue
            reading = sensors(m, now, with_stamp=True)
            if reading is None or (preview and (now - reading[0] > .035 or reading[0] <= last_observation)):
                if not preview or not sent:
                    break
                # Let the gait node follow the last bounded prediction until
                # feedback resumes. Never refresh it with a stale observation.
                time.sleep(.002)
                continue
            last_observation, sample = reading
            if t>=model.setup.duration:
                completed_at=now
                break
            if stream is None:
                q=model.command(t,sample)
            else:
                q=stream.target(t,sample)
                if q is None:
                    if stream.wait_for_reply(t, last, sent, time.monotonic()-last_send_wall):
                        time.sleep(.002)
                        continue
                    m.log('[entry] no fresh server response, stopping swing')
                    break
            if m.respawns!=m._generation:
                break
            if t<.10:
                m._kick_gains.publish(gains)
            if preview:
                if support is None:
                    support = model.landing_support(sample[0])
                    m.log(f'[mission 6] measured ankle support {support.round(3).tolist()} rad')
                future = model.preview(t, skill_window.STEPS, PERIOD)
                times = t + PERIOD * np.arange(skill_window.STEPS + 1)
                adjustment = model.support_curve(times, support)
                q[[4, 10]] += adjustment[0]
                future[:, [4, 10]] += adjustment[1:]
                trajectory_pub.publish(skill_window.trajectory(now, q, future))
            else:
                m._kick_commands.publish(JointState(name=list(drive.NAMES),position=q.tolist()))
            sent=True
            last_send_wall=time.monotonic()
            last=t
            ticks.append(round(t,4))
    finally:
        if sent and m.respawns==m._generation:
            rest=JointState(name=list(drive.NAMES),position=drive.REST.tolist())
            if completed_at is not None:
                mark_skill_end(rest, completed_at)
            m._kick_commands.publish(rest)
        m.stop()
        if stream is not None:
            stream.close()
            m.log(f'[entry] requests={stream.requests} late={stream.late} max feedback age={stream.max_age:.3f}s')
    if not sent:
        return False,False
    m.log(f'[mission 6] direct swing ticks {ticks}')
    return True,game.recover(m,deadline)


def ready(m, model, track, yaw, goal, fit, deadline):
    """Lock the stationary track only after approach. No extra blind walking."""
    now=sim_time(m)
    origin=m.position()
    if not track.usable(now,origin,game.PROFILE):
        return 'stale stance'
    delay=model.policy.delay(fit,track.xy,goal,now,3.3)
    if delay is None:
        return 'no clear crossing'
    trigger=now+delay
    locked=replace(game.PROFILE,blind_s=game.PROFILE.blind_s+delay+.32)
    first=last=None
    while time.monotonic()<deadline-6:
        m.stop()
        pose,now=m.position(),sim_time(m)
        if (not track.usable(now,pose,locked) or time.monotonic()-m._localization_wall>.4
                or math.dist(origin[:2],pose[:2])>.05 or now>trigger+.30):
            return 'stale stance'
        sample=sensors(m,now,with_stamp=True)
        if sample and game.ready_sample(sample[1]) and contact.supported(sample[1],contact.attitude(m,sample[1])):
            stamp,reading=sample
            if first is None or not 0.<=stamp-last<=.12:
                first=stamp
            last=stamp
            if last-first>=.08:
                rp=contact.attitude(m,reading)
                safe,stride,width=contact.launch_base(reading[0],rp)
                if not safe:
                    return 'unstable support'
                err=body_error(track,pose,yaw,model.setup.standoff_m,model.setup.lateral('left'),foot_frame=True)
                track.toe_offset=contact.alignment_offset(reading[0],'left',rp)
                err[:2]-=track.toe_offset
                if not game.contact_ready(err):
                    return 'stance drift'
                if now>=trigger:
                    gap=model.policy.clearance(fit,track.xy,goal,now)
                    if not np.isfinite(gap) or gap<0.:
                        return 'keeper moved'
                    m.log(f'[mission 6] direct ready ball={track.xy.round(3)} error={err.round(3)} '
                          f'stride={stride:.3f} width={width:.3f} target={goal:.2f} '
                          f'wait={delay:.3f} amplitude={np.linalg.norm(fit):.2f} margin={gap:.2f}')
                    return None
        else:
            first=last=None
        time.sleep(.013)
    return 'deadline'


def can_align(pose, xy, yaw, lateral):
    """At the rear wall a fresh full view can be better than the clipped waypoint."""
    if pose is None:
        return False
    axis=np.array([math.cos(yaw),math.sin(yaw)])
    delta=xy-np.asarray(pose[:2])
    forward=delta@axis
    side=delta@[-axis[1],axis[0]]-lateral
    return bool(1.16<=forward<=2.10 and abs(side)<.29 and abs(game.wrap_angle(yaw-pose[2]))<.24)


def rear_view(xy,yaw,lateral,*,distance=1.88):
    # Shorten along the strike axis, preserving the left-foot offset. A simple
    # coordinate clamp would introduce a sideways error near the rear wall.
    c,s=math.cos(yaw),math.sin(yaw)
    length=min(distance,(9.86-xy[1]+c*lateral)/max(.1,-s))
    return xy-length*np.array([c,s])-lateral*np.array([-s,c])


def moving_pair(m, vision, xy, yaw, lateral, deadline):
    """A short forward step pitches the head down. Still require two fresh full views."""
    origin=m.position()
    if not can_align(origin,xy,yaw,lateral):
        return None
    limit=min(deadline-8.,time.monotonic()+2.5)
    prev=None
    start=sim_time(m)
    if start is None:
        return None
    last=start
    try:
        while time.monotonic()<limit:
            pose,now=m.position(),sim_time(m)
            if (pose is None or now is None or not 0.<=now-start<=2.25
                    or time.monotonic()-m._localization_wall>.38
                    or math.dist(origin[:2],pose[:2])>.39 or math.dist(xy,pose[:2])<.98
                    or abs(game.wrap_angle(yaw-pose[2]))>.25):
                break
            m.cmd_vel(.20,0.,float(game.wrap_angle(yaw-pose[2])))
            seen=vision.ball(xy,timeout=.07)
            if full_ball(seen) and math.dist(xy,seen.xyz[:2])<.20:
                stamp=m._stamp(vision)
                if stamp<=start:
                    continue
                if prev is not None and same_ball(prev,seen,stamp-last):
                    m.log(f'[mission 6] moving pair at {last:.3f}, {stamp:.3f}')
                    return seen
                prev,last=seen,stamp
            time.sleep(.02)
    finally:
        m.stop()
    return None


def approach(m,model,vision,xy,yaw,goal,deadline,stats):
    pose=m.position()
    lateral=model.setup.lateral('left')
    if not can_align(pose,xy,yaw,lateral):
        view=rear_view(xy,yaw,lateral)
        limit=min(38.,deadline-time.monotonic())
        if (xy[1]>8.28 and pose is not None and 6.1<view[0]<12.3
                and segment_distance(xy,pose[:2],view)>.55):
            if not m.navigate(*view,yaw=yaw,timeout=limit,tolerance=.115):
                return 'navigation'
        elif not m._approach_behind(xy,yaw,limit,standoff=1.88,view_tolerance=.16):
            return 'navigation'
    else:
        m.log('[mission 6] hold current view and confirm the pair again')
    m.stop()
    fit=vision.learn_timing(deadline)
    if fit is None:
        return 'keeper not located'
    observed=paired_view(m,vision,xy,deadline)
    if observed is None and xy[1]>8.28:
        m.log(f'[mission 6] check for full views in motion at {m.position()}')
        observed=moving_pair(m,vision,xy,yaw,lateral,deadline)
    pose=m.position()
    if observed is None or pose is None:
        return 'no stationary pair'
    track=game.StationaryBall(observed.xyz[:2],m._stamp(vision),pose)
    if np.linalg.norm(track.xy-xy)>.24:
        return 'ball moved'
    for adjust in range(2):
        if not close_in(m,vision,track,yaw,model.setup.standoff_m,model.setup.lateral('left'),
                        game.PROFILE,deadline,stats,game.PROFILE.close_speed,
                        contact_ready=game.contact_ready,toe_offset=track.toe_offset):
            return 'alignment'
        updated=fit_keeper(vision.samples)
        if updated is not None:
            fit=updated
        if not 5.30<=track.xy[1]<=8.70 or not 7.0<=track.xy[0]<=11.5:
            return 'outside kick area'
        issue=ready(m,model,track,yaw,goal,fit,deadline)
        if adjust or issue is None:
            return issue
        if issue=='unstable support' and game.reset_support(m,track,deadline):
            continue
        if issue!='stance drift':
            return issue


def play(m,deadline):
    if os.getenv('HAIC_TEAM_INFERENCE_URL'):
        return m.fail('Local one-shot experiment has no deployed team endpoint')
    model=Strike(CHECKPOINT)
    m._prepare_joints()
    sensors(m,sim_time(m))
    vision=game.SoccerVision(m)
    stats=dict(swings=0,retreat_m=0.,recovered=False,visually_confirmed_goal=False)
    m.log(f'[mission 6] one-touch {CHECKPOINT.name}')
    item=m._first_ball(vision,deadline)
    for i in range(8):
        if item is None or time.monotonic()>=deadline-8.:
            break
        ball=np.array(item.xyz[:2])
        goal,yaw=model.policy.aim(ball)
        m.log(f'[mission 6] direct approach {i+1} ball={ball.round(3)} yaw={math.degrees(yaw):.1f}')
        issue=approach(m,model,vision,ball,yaw,goal,deadline,stats)
        if issue is None:
            sent,recovered=launch(m,model,deadline)
            if sent:
                stats.update(swings=1,recovered=recovered)
                item=game.watch_ball(m,vision,min(deadline,time.monotonic()+5.5))
                if item is not None:
                    stats['after']=list(map(float,item.xyz[:2]))
                    stats['visually_confirmed_goal']=bool(game.post_shot.in_goal(item.xyz[:2]))
                break
            issue='kick not started'
        m.log(f'[mission 6] direct approach withheld: {issue}')
        item=game.reacquire(m,vision,yaw,deadline,stats,issue)
        if item is None and time.monotonic()<deadline-40.:
            item=m._first_ball(vision,deadline)
    m.stop()
    m.log(f'[mission 6] one-touch result {stats}')
    return m.result(**stats)
