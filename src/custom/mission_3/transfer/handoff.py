"""Sensor-only residual and handoff for the end of the G1 hybrid jump."""
import hashlib
from pathlib import Path
import numpy as np

# Counterbalance while lowering both arms, with bounded feedback on lean and rate.
LIMITS = np.array([.92,.88,.8,.115,.115,.105,.10,.6,.17,.58,.17,44.])
ARM = np.array([15,16,17,18,22,23,24,25])
START = 193

class Handoff:
    def __init__(self, params):
        self.params = np.array(params, float)
        if (self.params.shape != LIMITS.shape or not np.isfinite(self.params).all()
                or (np.abs(self.params)>LIMITS+1e-8).any()
                or min(self.params[:3])<0. or self.params[11]<12.):
            raise ValueError('Invalid handoff coefficients')
        self.blend = np.tile(self.params[[0,1,2,2]], 2)

    @classmethod
    def load(cls, file):
        with np.load(file, allow_pickle=False) as data:
            model = Path(__file__).parent/'model/manifest.json'
            if str(data['model']) != hashlib.sha256(model.read_bytes()).hexdigest():
                raise ValueError('Handoff trained for another model')
            return cls(data['params'])

    def adjust(self, k, target, default, gyro, rotation):
        if k<=START:
            return target
        v=self.params
        u=min((k-START)/v[11],1.)
        w=u*u*(3.-2.*u)
        up=rotation.as_matrix()[2]
        pitch, roll = -up[0], up[1]
        cmd=target.copy()
        cmd[ARM]+=w*self.blend*(default[ARM]-target[ARM])
        ap=max(-.115,min(.115,v[4]+v[7]*(pitch-.06)+v[8]*gyro[1]))
        ar=max(-.10,min(.10,v[6]+v[9]*roll+v[10]*gyro[0]))
        for j in [0,6]:
            cmd[j]+=w*v[3]
            cmd[j+1]+=w*v[5]
            cmd[j+4]+=w*ap
            cmd[j+5]+=w*ar
        return cmd

    def accept(self,k,q,dq,gyro,rotation):
        return (k>=START+self.params[11] and rotation.as_matrix()[2,2]>.9659
                and np.linalg.norm(gyro)<.35 and np.max(np.abs(dq))<=1.)
