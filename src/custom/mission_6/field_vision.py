"""RGB-D component classifier and robust sliding fit to observed keeper positions."""
import math
import numpy as np
import cv2
from custom.perception import Detection,WorldDetection,floor_relative_height
from custom.mission_6.goal_timing import OMEGA,CENTRE

def candidates(rgb,z,K,T):
    h,p=floor_relative_height(z,K,T)
    if not np.isfinite(p).all() or np.linalg.norm(p[:2])>.22:
        return
    mask=((h>.031)&(h<.36)).astype('uint8')
    contours,_=cv2.findContours(cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),'uint8')),
                               cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x,y,w,b=cv2.boundingRect(c)
        if not (5<=w<=205 and 4<=b<=195 and .22<w/b<4.0):continue
        area=cv2.contourArea(c)
        if area<18 or area<.2*w*b:continue
        region=np.zeros((b,w),'uint8')
        cv2.drawContours(region,[c-np.array([x,y],np.int32)],-1,1,-1)
        v,u=np.nonzero(region & mask[y:y+b,x:x+w])
        if len(u)<16:continue
        u+=x
        v+=y
        depth=z[v,u].astype(float)
        d=float(np.median(depth))
        H,W=z.shape
        edge=x<=1 or x+w>=W-2
        clipped=y<=1 or y+b>=H-2
        if edge and clipped:continue
        sx,sy=w*d/K[0,0],b*d/K[1,1]
        if (not edge and not .105<sx<.40) or (not clipped and not .085<sy<.39):continue
        pts=np.column_stack(((u-K[0,2])*depth/K[0,0],(v-K[1,2])*depth/K[1,1],depth))
        pix=cv2.cvtColor(rgb[v,u][:,None,:],cv2.COLOR_RGB2HSV)[:,0]
        neutral=pix[:,1]<95
        # Initialize from the visible surface and robustly fit a sphere of radius 11 cm.
        pts=pts[::max(1,len(pts)//350)]
        mid=np.median(pts,axis=0)
        centre=mid+.08*mid/max(1e-6,np.linalg.norm(mid))
        for _ in range(6):
            delta=centre-pts
            dist=np.maximum(np.linalg.norm(delta,axis=1),1e-6)
            J=delta/dist[:,None]
            wt=np.minimum(1.,.012/np.maximum(abs(dist-.11),1.e-6))
            step=np.linalg.solve(J.T@(wt[:,None]*J)+np.eye(3)*.02,J.T@(wt*(dist-.11)))
            centre-=np.clip(step,-.035,.035)
        error=np.abs(np.linalg.norm(centre-pts,axis=1)-.11)
        xyz=T[:3,:3]@centre+T[:3,3]
        above=xyz[2]-p@[xyz[0],xyz[1],1.]
        xyz[:2]+=p[:2]*(xyz[2]-.79)
        values=[abs(above-.11),np.median(error),np.mean(error<.012),
                abs(sx-.215) if not edge else .02,abs(sy-.21) if not clipped else .02,
                np.mean(neutral),np.mean(neutral&(pix[:,2]>85)),
                np.mean(neutral&(pix[:,2]<70)),pix[:,2].std()/128,
                area/(w*b),4*np.pi*area/max(1,cv2.arcLength(c,True)**2),
                abs(np.percentile(h[v,u],96)-.21)]
        yield (x,y,w,b),np.asarray(values),xyz,area

class BallModel:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:
            self.mu,self.sd,self.w=f['mu'],f['sd'],f['w']
            if (self.mu.shape!=(12,) or self.w.shape!=(13,) or self.sd.shape!=(12,) or
                    np.any(self.sd<=0) or not np.isfinite(np.r_[self.mu,self.sd,self.w]).all()):
                raise ValueError('invalid RGB-D classifier')
    def score(self,x):
        logit=((x-self.mu)/self.sd).clip(-4,4)@self.w[:-1]+self.w[-1]
        return 1/(1+np.exp(-np.clip(logit,-30,30)))
    def detect(self,frame,T,expected=None):
        options=[]
        for box,f,xyz,area in candidates(frame.rgb,frame.depth,frame.intrinsic,T):
            x,y,w,h=box
            if not (5.9<=xyz[0]<=12.6 and .5<=xyz[1]<=9.8):continue
            conf=float(self.score(f))
            if conf<.65 or f[0]>.065 or f[1]>.022 or f[2]<.48 or f[5]<.48:continue
            apart=0 if expected is None else math.dist(xyz[:2],expected[:2])
            d=Detection('ball',(x+(w-1)/2,y+(h-1)/2),box,area,conf)
            options.append((conf-.10*min(apart,4),WorldDetection(d,tuple(xyz))))
        return max(options,key=lambda a:a[0])[1] if options else None

def lidar_keeper_x(points):
    """Estimate the upright cluster in the keeper lane from a levelled scan."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        return None
    x, y, z = points.T
    band = ((np.abs(x-CENTRE) < 2.52) & (y > 2.31) & (y < 3.03)
            & (z > .29) & (z < 1.56))
    if np.count_nonzero(band) < 8 or np.ptp(z[band]) < .52:
        return None
    left, right = np.percentile(x[band], [5, 95])
    if not .12 < right-left < .92:
        return None
    return float(.5*(left+right))


def keeper_fit(samples,now):
    """Fit the two Fourier coefficients from samples stamped in simulation time."""
    if now is None or not np.isfinite(now):return None
    data={t:x for t,x in samples if np.isfinite(t+x) and 0<=now-t<=55 and abs(x-CENTRE)<2.65}
    if len(data)<4:return None
    t,x=np.array(sorted(data.items())[-85:]).T
    if np.ptp(t)<.48:return None
    A=np.c_[np.sin(t*OMEGA),np.cos(t*OMEGA)]
    if np.linalg.cond(A)>4:return None
    weights=np.ones(len(t))
    for _ in range(5):
        fit=np.linalg.lstsq(A*weights[:,None],(x-CENTRE)*weights,rcond=None)[0]
        err=np.abs(A@fit+CENTRE-x)
        weights=np.sqrt(np.minimum(1.,.085/np.maximum(.001,err)))
    good=err<.22
    if (np.count_nonzero(good)<max(4,.70*len(t)) or not 1.15<np.linalg.norm(fit)<2.48
            or np.linalg.cond(A[good])>4):return None
    return fit

def keeper_at(fit,t):
    return CENTRE+fit[0]*np.sin(OMEGA*t)+fit[1]*np.cos(OMEGA*t)

def aim(policy,xy,fit,eta):
    """Allow a small change in direction to avoid a long approach or a crowded lane."""
    x,y=xy
    best=None
    for target in (8.5,10.,8.85,9.65,9.25):
        yaw=math.atan2(1.96-y,target-x)-math.radians(policy.bias_deg)
        slots=np.arange(.14,3.14,.055)
        gaps=policy.clearance(fit,xy,target,eta+slots)
        score=float(np.max(np.minimum(1.12,gaps)-.058*slots))-.85*abs(yaw+math.pi/2)
        if best is None or score>best[0]:best=score,target,yaw
    return best[1:]

def backward_lean(q,accel):
    """Stationary pitch from the two leg chains and the measured gravity direction."""
    legs=.5*sum(q[i] for i in (0,3,4,6,9,10))
    gravity=math.atan2(accel[0],math.hypot(accel[1],accel[2]))
    return .5*(legs+gravity)
