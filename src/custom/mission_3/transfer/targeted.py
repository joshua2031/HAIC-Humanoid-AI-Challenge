"""Conditional balance recovery, driven by IMU and encoder measurements."""
import numpy as np
if __package__:
    from .sensor_balance import SensorBalance, observation
else:
    from sensor_balance import SensorBalance, observation
from pathlib import Path
from hashlib import sha256

FRAMES = (148,159,165)
THRESHOLD = .20


class TargetedBalance(SensorBalance):
    def __init__(self,reference,weights,median,scale,logit,frames=FRAMES):
        super().__init__(reference,weights)
        self.frames = tuple(frames)
        if self.frames not in (FRAMES,(148,152,156),(140,144,148)):
            raise ValueError('Unsupported observation window')
        self.median = np.asarray(median,float)
        self.scale = np.asarray(scale,float)
        self.logit = np.asarray(logit,float)
        if (self.median.shape != (24,) or self.scale.shape != (24,) or self.logit.shape != (49,)
                or not np.isfinite(np.r_[self.median,self.scale,self.logit]).all()
                or (self.scale<.002).any()):
            raise ValueError('Invalid recovery classifier')
        self.reset()

    def reset(self):
        self.history = []
        self.risk = None

    @classmethod
    def load(cls,path):
        base = Path(path).parent
        with np.load(path,allow_pickle=False) as z:
            for key,name in [('model','model/manifest.json'),('handoff','handoff.npz')]:
                if str(z[key]) != sha256((base/name).read_bytes()).hexdigest():
                    raise ValueError('Incompatible jump or handoff model')
            return cls(z['reference'],z['weights'],z['median'],z['scale'],z['logit'],z.get('frames',FRAMES))

    def adjust(self,k,target,q,dq,rate,rotation):
        if k==0:
            self.reset()
        if k in self.frames:
            if len(self.history)!=self.frames.index(k):
                raise ValueError('Incomplete sensor history')
            state = observation(q,dq,rate,rotation).ravel()
            if not np.isfinite(state).all():
                raise ValueError('Non-finite recovery observation')
            self.history.append(state)
            if k==self.frames[-1]:
                z = np.clip((np.concatenate(self.history)-self.median)/self.scale,-5.,5.)
                score = self.logit @ np.r_[z, np.abs(z), 1.]
                self.risk = 1./(1.+np.exp(-np.clip(score,-40.,40.)))
        if self.risk is None or self.risk<THRESHOLD:
            return target
        return super().adjust(k,target,q,dq,rate,rotation)
