"""Estimate two perpendicular walls using a scan, IMU levelling and waist encoders."""
import numpy as np
from scipy.spatial.transform import Rotation

def estimate(cloud, q, rotation, expected):
    # Positions and axes from the public G1 kinematic chain.
    base=rotation*Rotation.from_euler('ZXY',q[12:15])
    offset=(rotation*Rotation.from_euler('z',q[12])).apply([-.0039635,0.,.044])
    points=base.apply(cloud+[.0054,0.,.52258])+offset
    points=points[(points[:,2]>.0)&(points[:,2]<1.62)]
    if len(points)<60:return
    residual=np.zeros(3)
    walls=np.array([13.,21. if expected[1]>15.75 else 10.5])
    for radius in [.48,.30,.16,.08,.05]:
        xy=Rotation.from_euler('z',residual[2]).apply(points)[:,:2]
        err=walls-expected[:2]-residual[:2]-xy
        xx=np.flatnonzero((abs(err[:,0])<radius)&(np.abs(xy[:,1])<4.5))
        yy=np.flatnonzero((abs(err[:,1])<radius)&(np.abs(xy[:,0])<5.0))
        if len(xx)<15 or len(yy)<10:return
        a=np.zeros((len(xx)+len(yy),3))
        a[:len(xx),0]=1.; a[len(xx):,1]=1.
        a[:,2]=np.r_[-xy[xx,1],xy[yy,0]]
        e=np.r_[err[xx,0],err[yy,1]]
        residual+=np.linalg.lstsq(a,e,rcond=1e-6)[0]
    return np.round(np.r_[expected[:2]+residual[:2],np.degrees(rotation.as_euler('xyz')[2]+residual[2]),np.median(abs(e)),len(xx),len(yy)],3)

