"""Bounded sensor corrections for the final part of the second and third landings."""
import numpy as np
from hashlib import sha256
from pathlib import Path
from .third import ThirdDriver
from .sensor_balance import observation

START=152
STOP=202
LIMIT=np.array([.090,.082,.060,.05,.065])
SLEW=np.array([.022,.014,.014,.010,.019])
SCALE=np.array([[.10,1.2,.09,1.6],[.08,1.0,.09,1.1]])
BOUNDS=np.r_[np.tile(LIMIT,3),.07,.07,.06,.05,.04,.04,.05,.04]

class Landing:
    """Three successive leg adjustments plus feedback about the successful landing trace."""
    begin=START
    transitions=(160,173)

    def __init__(self,w,reference):
        self.w=np.asarray(w,float)
        self.ref=np.asarray(reference,float)
        if (self.w.shape!=BOUNDS.shape or not np.isfinite(self.w).all()
            or (abs(self.w)>BOUNDS+1e-9).any() or self.ref.shape!=(STOP-self.begin,2,4)
            or not np.isfinite(self.ref).all() or np.max(abs(self.ref))>80):
            raise ValueError('Invalid landing model')
        self.reset()

    def reset(self):
        self.last=np.zeros(5)
        self.peak=0.

    def __call__(self,k,cmd,z):
        if not self.begin<=k<STOP:return cmd
        if k==self.begin:self.reset()
        err=(z-self.ref[k-self.begin])/SCALE
        if not np.isfinite(err).all():raise ValueError('Invalid landing observation')
        e=np.clip(err,-2.,2.)
        f=np.clip(e[0,0]+.65*e[0,1],-1.,1.)
        t=np.clip(e[0,2]+.5*e[0,3],-1.,1.)
        s=np.clip(e[1]@[1.,.65,.26,.20],-1.,1.)
        j=0 if k<self.transitions[0] else 5 if k<self.transitions[1] else 10
        v=self.w[j:j+5].copy()
        v[:2]+=self.w[15:17]*f+self.w[17:19]*t
        v[2:4]+=self.w[19:21]*s
        v[4]+=self.w[21]*t+self.w[22]*f
        fade=min(1.,(k-self.begin+1)/3.,(STOP-1-k)/12.)
        target=fade*np.clip(v,-LIMIT,LIMIT)
        self.last+=np.clip(target-self.last,-SLEW,SLEW)
        self.peak=max(self.peak,float(abs(self.last).max()))
        hp,ap,hr,ar,knee=self.last
        out=cmd.copy()
        for i in (0,6):
            out[i]+=hp
            out[i+1]+=hr
            out[i+3]+=knee
            out[i+4]+=ap
            out[i+5]+=ar
        return out


class Touchdown(Landing):
    begin=140
    transitions=(148,157)


STEP_LIMIT=np.tile([.145,.105,.095,.150],2)
DEPENDS=('model/manifest.json','third.npz','pitch.npz','second.npz','handoff.npz',
         'sensor_balance.npz','link.json','hybrid_fast.json','stride.json','launch.npz')

def features(z,center,scale):
    x=np.clip((z.ravel()-center)/scale,-4.,4.)
    return np.r_[1.,x,np.abs(x)]


class Selector:
    def __init__(self,control,center,scale,beta,cut):
        self.control=control
        self.center=np.asarray(center,float)
        self.scale=np.asarray(scale,float)
        self.beta=np.asarray(beta,float)
        self.cut=float(cut)
        if (self.center.shape!=(8,) or self.scale.shape!=(8,) or self.beta.shape!=(17,)
                or not np.isfinite(np.r_[self.center,self.scale,self.beta]).all()
                or np.min(self.scale)<.005 or np.max(np.abs(self.beta))>10 or not 0.<=self.cut<=2.):
            raise ValueError('Invalid landing selector')

    def score(self,z):
        if z.shape!=(2,4) or not np.isfinite(z).all():raise ValueError('Invalid landing sensors')
        return float(features(z,self.center,self.scale)@self.beta)


class Rebound:
    def __init__(self,step,early,late):
        self.step=np.asarray(step,float)
        if (self.step.shape!=(8,) or not np.isfinite(self.step).all()
                or (np.abs(self.step)>STEP_LIMIT+1.e-9).any()):
            raise ValueError('Invalid handover motion')
        self.selectors=(early,late)
        self.reset()

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as a:
            for name in DEPENDS:
                if str(a[name])!=sha256((Path(path).parent/name).read_bytes()).hexdigest():
                    raise ValueError('Incompatible landing model')
            def get(prefix,model):
                return Selector(model(a[prefix+'w'],a[prefix+'reference']),
                                *[a[prefix+k] for k in ('center','scale','beta','cut')])
            return cls(a['step'],get('pre_',Touchdown),get('post_',Landing))

    def reset(self):
        self.active=False
        self.signal=None
        self.choice=0
        self.scores=[None,None]
        for s in self.selectors:s.control.reset()

    def handover(self,k,cmd,z):
        if k<198:return cmd
        if not np.isfinite(z).all():raise ValueError('Invalid handover sensors')
        if k==198:
            # 80 ms pitch projection. Only adjust near level and rotating backwards.
            self.signal=float(z[0,0]+.08*z[0,1])
            self.active=bool(-.15<self.signal<-.02 and -.10<z[0,0]<.035 and -.9<z[0,1]<-.10)
        if not self.active:return cmd
        u=min(1.,(k-197)/10.)
        v=min(1.,max(0.,(k-208)/12.))
        hip,ankle,knee,waist=u*((1-v)*self.step[:4]+v*self.step[4:])
        out=cmd.copy()
        for i in (0,6):
            out[i]+=hip
            out[i+4]+=ankle
            out[i+3]+=knee
        out[14]+=waist
        return out

    def landing(self,k,cmd,z):
        if not 140<=k<STOP:return cmd
        for i,s in enumerate(self.selectors):
            if not self.choice and k==s.control.begin:
                self.scores[i]=s.score(z)
                if self.scores[i]>=s.cut:self.choice=i+1
        if not self.choice:return cmd
        return self.selectors[self.choice-1].control(k,cmd,z)


class ReboundDriver(ThirdDriver):
    def __init__(self, *, rebound, correct_step=True, correct_landing=True, **kwargs):
        super().__init__(**kwargs)
        self.rebound = rebound
        self.correct_step = correct_step
        self.correct_landing = correct_landing

    def action(self,k,prev):
        if k==0:self.rebound.reset()
        cmd,target=super().action(k,prev)
        if self.delayed and ((self.correct_step and self.n == 2 and k >= 198)
                             or (self.correct_landing and self.n == 3 and 140 <= k < STOP)):
            z=observation(self.q,self.dq,self.imu.gyro,self.imu.rotation)
            fn=self.rebound.handover if self.n==2 else self.rebound.landing
            cmd=fn(k,cmd,z)
        return cmd,target
