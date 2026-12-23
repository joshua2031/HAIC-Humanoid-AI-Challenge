"""Limited IMU and encoder feedback over the last part of flight and impact."""
from pathlib import Path
from hashlib import sha256

import numpy as np
from custom.mission_3.transfer.driver import Driver

BEGIN = 130
END = 216
SCALE = np.array([.13,.013,.145,.015,.011,.22,.026,.24,.025,.018,
                  .12,.013,.14,.012,.010,.21,.027,.23,.025,.017])
RAD = np.array([[.045,.060],[.038,.048]])


def observation(q, dq, rate, rotation):
    up = rotation.as_matrix()[2]
    thigh = .5*(q[0]+q[6])+.25*(q[3]+q[9])
    swing = .5*(dq[0]+dq[6])+.25*(dq[3]+dq[9])
    return np.array([[-up[0],rate[1],thigh,swing],
                     [up[1],rate[0],.5*(q[1]+q[7]),.5*(dq[1]+dq[7])]])


class SensorBalance:
    def __init__(self, reference, weights):
        self.reference = np.asarray(reference, dtype=float)
        w = np.asarray(weights, dtype=float)
        if (self.reference.shape != (END-BEGIN,2,4) or not np.isfinite(self.reference).all()
                or np.max(np.abs(self.reference)) > 80 or w.shape != (20,)
                or not np.isfinite(w).all() or (np.abs(w)>4*SCALE+1e-7).any()):
            raise ValueError('Incompatible sensor balance parameters')
        self.weights = w.reshape(2,2,5)

    @classmethod
    def load(cls, path):
        base = Path(path).parent
        with np.load(path, allow_pickle=False) as d:
            for key, file in [('model','model/manifest.json'),('handoff','handoff.npz')]:
                if str(d[key]) != sha256((base/file).read_bytes()).hexdigest():
                    raise ValueError('Incompatible jump or handoff model')
            return cls(d['reference'],d['weights'])

    def adjust(self,k,target,q,dq,rate,rotation):
        if not BEGIN <= k < END:
            return target
        error = observation(q,dq,rate,rotation)-self.reference[k-BEGIN]
        if not np.isfinite(error).all():
            raise ValueError('Invalid sensor balance input')
        diff = (self.weights[:,:,:4] @ error[:,:,None])[:,:,0] + self.weights[:,:,4]
        # Avoid abrupt changes around landing. Bound the combined leg adjustment.
        fade = min(1., (k-BEGIN+1)/10., (END-k)/23.)
        hp,ap,hr,ar = (fade*np.clip(diff,-RAD,RAD)).ravel()
        out = target.copy()
        for i in (0,6):
            out[i] += hp
            out[i+1] += hr
            out[i+4] += ap
            out[i+5] += ar
        return out


class SensorDriver(Driver):
    def __init__(self, *, balance, **kwargs):
        super().__init__(**kwargs)
        self.balance = balance

    def action(self,k,prev):
        target, history = super().action(k,prev)
        if self.balance is not None:
            target = self.balance.adjust(k,target,self.q,self.dq,self.imu.gyro,self.imu.rotation)
        return target, history
