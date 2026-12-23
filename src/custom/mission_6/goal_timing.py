"""Estimate goalkeeper motion from public RGB-D, then choose the approach and launch time."""
from __future__ import annotations

import math
import cv2
import numpy as np

OMEGA = 2*math.pi/3.
CENTRE = 9.25


def keeper_x(rgb, depth, intrinsic, transform):
    # A nearby goalkeeper may have only blue shorts or socks in the head camera.
    hsv = cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    yellow = cv2.inRange(hsv,(14,105,70),(37,255,255))
    blue = cv2.inRange(hsv,(95,80,25),(131,255,255))
    v,u = np.where((yellow | blue) > 0)
    if len(v)<35:
        return None
    z=depth[v,u]
    good=np.isfinite(z)&(z>.15)&(z<10.)
    u,v,z=u[good],v[good],z[good]
    K=intrinsic
    camera=np.column_stack(((u-K[0,2])*z/K[0,0],(v-K[1,2])*z/K[1,1],z))
    x,y,h=(camera@transform[:3,:3].T + transform[:3,3]).T
    keep=(x>6.5)&(x<12.0)&(y>2.05)&(y<3.18)&(h>.11)&(h<1.65)
    if np.count_nonzero(keep)<35:
        return None
    lo,hi=np.percentile(x[keep],[5,95])
    if hi-lo>1.05:
        return None
    return float((hi+lo)/2)


def fit_keeper(observations):
    """Only image timestamps and localized observations. Reject ill-conditioned fits."""
    if len(observations)<3: return None
    times,x=np.asarray(observations,float).T
    if len(np.unique(times))<3 or not np.all(np.isfinite(x+times)): return None
    A=np.column_stack((np.sin(OMEGA*times),np.cos(OMEGA*times)))
    if np.linalg.cond(A)>5: return None
    weights=np.linalg.lstsq(A,x-CENTRE,rcond=None)[0]
    residuals=(A@weights+CENTRE)-x
    if not (1.1<np.linalg.norm(weights)<2.60) or np.mean(residuals**2)>.23**2:
        return None
    return weights


def clearance(fit, t, ball, goal_x):
    # Account for variation in contact time across gait phases. Require margin
    # along the entire path through the public goalkeeping strip.
    y=np.linspace(min(2.94,ball[1]),2.25,7)
    x=ball[0]+(goal_x-ball[0])*(ball[1]-y)/max(ball[1]-1.25,.1)
    phase=OMEGA*(t + np.linspace(-.32,.32,9)[:,None] + (2.60-y)/2.)
    keeper=CENTRE+fit[0]*np.sin(phase)+fit[1]*np.cos(phase)
    return float(np.min(np.abs(keeper-x))-.35-.11-.16)


def choose(fit, ball, now, travel, target=None):
    # Reject long diagonal approaches. Include the natural straight line.
    if target is None:
        options=[float(np.clip(ball[0],7.72,10.78)),7.72,10.78,CENTRE]
    else:
        options=[target]
    scores=[]
    for goal_x in options:
        angle=math.atan2(goal_x-ball[0],ball[1]-1.25)
        if abs(angle)>.72 and target is None: continue
        for delay in np.arange(0.,3.,.05):
            gap=clearance(fit, now+travel+delay,ball,goal_x)
            scores.append((gap-.36*abs(angle)-.03*delay,float(goal_x),float(delay),gap))
    if not scores: return None
    _,goal_x,delay,gap=max(scores)
    return goal_x,delay,gap
