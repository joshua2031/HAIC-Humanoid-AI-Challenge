"""Optional second-jump support using only joint encoders, pelvis IMU and the motion clock."""
from hashlib import sha256
from pathlib import Path
import numpy as np

from .ros_player import Player as PreviousPlayer
from .contact import ContactDriver
from .driver import LOCATION
from .sensor_balance import observation
from .stance import Stance, END

DEPENDS = ('contact.npz','rebound.npz','second.npz','pitch.npz','launch.npz',
           'sensor_balance.npz','handoff.npz','model/manifest.json','hybrid_fast.json')


def capture(z,q,dq,gyro):
    x=np.r_[z.ravel(),q[:12],dq[:12],gyro[2]]
    if x.shape!=(33,) or not np.isfinite(x).all():
        raise ValueError('Invalid stance sensors')
    return x


class RotationControl:
    def __init__(self, frames, center, scale, coef, cut, weights, reference):
        self.frames=tuple(int(k) for k in frames)
        if (self.frames not in ((145,),(148,),(130,135,140,144,145),(130,135,140,147,148))
                or not np.array_equal(frames,self.frames)):
            raise ValueError('Invalid stance decision timing')
        self.center=np.asarray(center,float)
        self.scale=np.asarray(scale,float)
        self.coef=np.asarray(coef,float)
        self.cut=float(cut)
        size=33*len(self.frames)
        if (self.center.shape!=(size,) or self.scale.shape!=(size,) or self.coef.shape!=(size+1,)
                or not np.isfinite(np.r_[self.center,self.scale,self.coef]).all()
                or np.max(abs(self.coef))>50 or np.min(self.scale)<.009 or not .1<=self.cut<=.99):
            raise ValueError('Invalid stance prediction parameters')
        self.motion=Stance(self.frames[-1],weights,reference)
        self.reset()

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            for name in DEPENDS:
                if str(f[name])!=sha256((Path(path).parent/name).read_bytes()).hexdigest():
                    raise ValueError('Incompatible stance model')
            return cls(*(f[k] for k in ('frames','center','scale','coef','cut','weights','reference')))

    def reset(self):
        self.samples=[]
        self.active=False
        self.score=None
        self.motion.reset()

    def adjust(self,k,cmd,q,dq,gyro,rotation):
        if k in self.frames:
            if self.frames.index(k)!=len(self.samples):
                raise ValueError('Missing stance measurements')
            z=observation(q,dq,gyro,rotation)
            self.samples.append(capture(z,q,dq,gyro))
            if k==self.frames[-1]:
                x=np.clip((np.concatenate(self.samples)-self.center)/self.scale,-4.,4.)
                v=x@self.coef[:-1]+self.coef[-1]
                self.score=float(1./(1.+np.exp(-np.clip(v,-40.,40.))))
                self.active=self.score>=self.cut
        if not self.active or k>=END:return cmd
        return self.motion.adjust(k,cmd,observation(q,dq,gyro,rotation))


class RotationDriver(ContactDriver):
    def __init__(self, previous, guard):
        super().__init__(delayed=previous.delayed,handoff=previous.handoff,balance=previous.balance,
                         launch=previous.launch,second=previous.second,pitch=previous.pitch,
                         third=previous.third,rebound=previous.rebound,contact=previous.second_landing,
                         correct_step=previous.correct_step,correct_landing=previous.correct_landing)
        self.guard=guard

    def action(self,k,prev):
        if k==0:self.guard.reset()
        cmd,target=super().action(k,prev)
        if self.n==2 and self.delayed and self.guard.frames[0]<=k<END:
            cmd=self.guard.adjust(k,cmd,self.q,self.dq,self.imu.gyro,self.imu.rotation)
        return cmd,target


class Player(PreviousPlayer):
    """Reuse the original subscriptions, velocity segments, gate and release sequence."""
    def __init__(self,node,route):
        if route!='hybrid_brake':
            raise ValueError('Unknown rotation control route')
        super().__init__(node,'hybrid_contact')
        self.d=RotationDriver(self.d,RotationControl.load(LOCATION/'stance.npz'))

    def advance(self):
        last=self.last
        super().advance()
        if self.last!=last and self.d.n==2:
            k=self.d.frame
            law=self.d.guard
            if k in (law.frames[-1],160,179) and law.score is not None:
                self.node.log(f'[brake] frame={k} risk={law.score:.6f} enabled={int(law.active)} '
                              f'peak_rad={law.motion.peak:.6f}')
