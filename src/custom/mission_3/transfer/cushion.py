"""Short second-jump leg targets, with feedback on knee motion and angular rate."""
import numpy as np

LIMIT=np.tile([.25,.16,.16,.34,.29,.15],2)
RATE=np.tile([.10,.07,.07,.14,.13,.07],2)
BOUNDS=np.r_[LIMIT,.92*LIMIT,.75*LIMIT,.14,.14,.15,.10,.12,.11]
STOP=183

class Cushion:
    def __init__(self,begin,weights):
        self.begin=int(begin)
        self.w=np.array(weights,float)
        if (self.begin not in range(142,157) or self.w.shape!=BOUNDS.shape or
                not np.isfinite(self.w).all() or np.any(abs(self.w)>BOUNDS+1.e-10)):
            raise ValueError('Invalid landing feedback')
        self.reset()

    def reset(self):
        self.peak=0.
        self.last=np.zeros(12)

    def adjust(self,k,cmd,z,q,dq):
        if k<self.begin or k>=STOP:return cmd
        if k==self.begin:self.reset()
        base=0 if k<152 else 12 if k<162 else 24
        u=self.w[base:base+12].copy()
        pitch=(z[0,0]+.09*z[0,1]-(.29 if k<152 else .18 if k<162 else .12))/.18
        roll=(z[1,0]+.065*z[1,1])/.15
        pitch=min(1.,max(-1.,pitch))
        roll=min(1.,max(-1.,roll))
        for j in (0,6):
            compression=(q[j+3]+.055*dq[j+3]-(1.7 if k<152 else 2.12 if k<162 else 1.94))/.28
            compression=min(1.,max(-1.,compression))
            u[j]+=self.w[36]*pitch+self.w[37]*compression
            u[j+3]+=self.w[38]*compression
            u[j+4]+=self.w[39]*pitch
            u[j+1]+=self.w[40]*roll
            u[j+5]+=self.w[41]*roll
        fade=min(1.,(k-self.begin+1)/2.,(STOP-1-k)/13.)
        self.last+=np.clip(np.clip(u,-LIMIT,LIMIT)*fade-self.last,-RATE,RATE)
        self.peak=max(self.peak,float(abs(self.last).max()))
        out=cmd.copy()
        out[:12]+=self.last
        return out
