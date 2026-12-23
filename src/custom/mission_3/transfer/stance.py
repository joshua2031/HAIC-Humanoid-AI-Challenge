"""Adjust left and right leg targets for a soft touchdown, using leg and IMU feedback."""
import numpy as np

LIMIT=np.tile(np.array([.18,.16,.16,.18,.22,.18]),2)
SLEW=np.tile(np.array([.05,.048,.045,.052,.070,.058]),2)
BOUNDS=np.r_[LIMIT,LIMIT*.8,.075,.075,.08,.08]
END=180

class Stance:
    def __init__(self,start,w,ref):
        self.start=int(start)
        self.w=np.asarray(w,float)
        self.ref=np.asarray(ref,float)
        if (not 145<=self.start<=151 or self.w.shape!=BOUNDS.shape or not np.isfinite(self.w).all()
                or np.any(abs(self.w)>BOUNDS+1e-10) or self.ref.shape!=(END-start,2,4)
                or not np.isfinite(self.ref).all() or np.max(abs(self.ref))>80.):
            raise ValueError('Invalid stance model')
        self.reset()

    def reset(self):
        self.last=np.zeros(12)
        self.peak=0.

    def adjust(self,k,cmd,z):
        if not self.start<=k<END:return cmd
        if z.shape!=(2,4) or not np.isfinite(z).all():
            raise ValueError('Invalid stance measurement')
        if k==self.start:self.reset()
        dz=z-self.ref[k-self.start]
        x=np.clip((dz[0,0]+.09*dz[0,1])/.17,-1.,1.)
        y=np.clip((dz[1,0]+.10*dz[1,1])/.13,-1.,1.)
        u=self.w[:12].copy() if k<155 else self.w[12:24].copy()
        for i in (0,6):
            u[i]+=self.w[24]*x
            u[i+4]+=self.w[25]*x
            u[i+1]+=self.w[26]*y
            u[i+5]+=self.w[27]*y
        fade=min(1.,(k-self.start+1)/3.,(END-1-k)/17.)
        self.last+=np.clip(np.clip(u,-LIMIT,LIMIT)*fade-self.last,-SLEW,SLEW)
        self.peak=max(self.peak,float(abs(self.last).max()))
        out=cmd.copy()
        out[:12]+=self.last
        return out
