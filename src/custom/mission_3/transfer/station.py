"""Fit the landing walkway from LiDAR and regulate the approach to the second jump."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
if __package__:
    from .wall import estimate
else:
    from wall import estimate


def floor_edge(cloud, q, rot, x, y):
    """Measure the landing beyond gap 3, excluding the two fixed side paths."""
    base=rot*Rotation.from_euler('ZXY',q[12:15])
    offset=(rot*Rotation.from_euler('z',q[12])).apply([-.0039635,0.,.044])
    xyz=base.apply(cloud+[.0054,0.,.52258])+offset+[x,y,.777]
    floor=xyz[(abs(xyz[:,2])<.15)&(xyz[:,0]>7.)&(xyz[:,0]<11.60)&
              (xyz[:,1]>13.55)&(xyz[:,1]<16.35)]
    return walkway(floor[:,1])


def entry_edge(cloud, q, imu):
    """Independent observation while stopped before the first jump."""
    rot = Rotation.from_euler('z', np.pi)*imu
    pose = estimate(cloud[::4], q, rot, [12.30, 20.30])
    if pose is None or not np.isfinite(pose).all() or pose[3] > .015:
        return None
    x,y,yaw = pose[:3]
    if not (11.9 < x < 12.7 and 19.85 < y < 20.65 and -105. < yaw < -66.):
        return None
    rot = Rotation.from_euler('z', np.deg2rad(yaw)-rot.as_euler('xyz')[2])*rot
    return floor_edge(cloud, q, rot, x, y)


def scan_pose(cloud,q,imu,elapsed,prior=None):
    if not 1.18<=elapsed<=1.42:
        return None
    cloud=np.asarray(cloud)
    if cloud.ndim!=2 or cloud.shape[1]!=3 or not 250<=len(cloud)<=65536:
        return None
    cloud=cloud[np.isfinite(cloud).all(1)]
    if len(cloud)<250 or not np.isfinite(q[12:15]).all():
        return None
    # Relative heading is initialized facing west at the common entry.
    rot=Rotation.from_euler('z',np.pi)*imu
    pose=estimate(cloud[::4],q,rot,[12.31,17.88-.56*(elapsed-1.34)])
    if pose is None or not np.isfinite(pose).all() or pose[3]>.015:
        return None
    x,y,yaw=pose[:3]
    if not (11.94<x<12.64 and abs(y-17.88+.56*(elapsed-1.34))<.29 and -95.<yaw<-66.):
        return None
    rot=Rotation.from_euler('z',np.deg2rad(yaw)-rot.as_euler('xyz')[2])*rot
    edge=floor_edge(cloud,q,rot,x,y)
    if edge is None:
        edge=prior
    elif prior is not None and abs(edge-prior) > .12:
        return None
    if edge is None:return None
    return np.array([x,y,yaw,edge])


def final_approach(segment, pose):
    """The last platform stays put even when the middle landing shifts."""
    if pose is None or not np.isfinite(pose).all():
        return segment
    _, y, _ = pose
    if abs(y-14.91) < .05:
        return segment
    # Keep the calibrated slow-down and standstill. Adjust only the cruise
    # from the observed second landing, at about 0.59 m/s and 50 Hz.
    correction = int(np.clip(round((y-14.91)*50/segment[1]), -25, 15))
    return [segment[0]+correction, *segment[1:]]


def walkway(ordinates):
    # The third landing walkway covers a known common strip in every permitted
    # order. Score a continuous floor band and inspect empty space on both sides.
    y=np.asarray(ordinates)
    if len(y)<38 or not np.isfinite(y).all():return None
    candidates=np.arange(15.0,15.86,.01)
    delta=y[:,None]-candidates
    inside=(delta>=-1.158)&(delta<=.008)
    outside=((delta<-1.17)&(delta>-1.46))|((delta>.02)&(delta<.31))
    score=inside.sum(0)-1.8*outside.sum(0)
    idx=int(np.argmax(score))
    data=y[inside[:,idx]]
    if len(data)<37 or np.ptp(data)<1.03 or outside[:,idx].sum()>max(5,.16*len(data)):
        return None
    if np.histogram(data,bins=6)[0].min()<2:
        return None
    # Combine both boundaries of the known 1.15 m-wide strip.
    edge=.5*(np.max(data)+np.min(data)+1.15)
    return float(edge) if 14.96<edge<15.9 else None


class Approach:
    def __init__(self,path=None):
        cfg=json.loads((path or Path(__file__).with_name('approach.json')).read_text())
        self.coef=np.asarray(cfg['coef'],float)
        self.target_y=float(cfg['target_y'])
        if (self.coef.shape!=(5,3) or
                not np.isfinite(self.coef).all() or not np.isfinite(self.target_y) or
                np.max(np.abs(self.coef))>2. or not .009<self.coef[1,0]<.017 or
                not 16.75<self.target_y<16.97 or np.linalg.cond(self.coef[2:])>10.):
            raise ValueError('Invalid second-jump approach calibration')

    def decide(self,pose,t,segment):
        if pose is None or not np.isfinite(pose).all():return segment
        x,y,yaw,edge=pose
        if not 14.96 < edge < 15.90:
            return segment
        a=np.deg2rad(yaw)
        c,s=np.cos(a),np.sin(a)
        forward,left,_=self.coef[0]+(1.40-t)*np.array([.5808,-.19,-.0982])
        predicted_y=y+s*forward+c*left
        # Track a moving landing rather than a fixed takeoff y. For the
        # stock northern extreme keep the calibrated stopping point. The
        # third landing edge can slide south by 0.75 m across the 120 orders.
        target = min(self.target_y, edge+1.36)
        shortfall=target-predicted_y
        if abs(shortfall) < .033:
            return segment
        count,vx,vy,wz=segment
        # The approach speed is already close to the gait limit. Add only
        # bounded cruise ticks, then preserve the original braking segment.
        extra = int(np.clip(round(-shortfall/self.coef[1,0]), 0, 22))
        count += extra
        shortfall += extra*self.coef[1,0]
        change=np.linalg.solve(self.coef[2:].T, [shortfall*s,shortfall*c,0.])
        return [count,round(vx+float(np.clip(change[0],-.119,.018)),4),vy,wz]
