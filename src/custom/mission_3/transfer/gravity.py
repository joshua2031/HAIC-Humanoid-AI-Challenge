"""Use the direction of gravity while stationary to recalibrate the jump controller."""
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation
from custom.mission_3.transfer.policy import AttitudeEstimator
if __package__:
    from .sensor_balance import SensorDriver
else:
    from sensor_balance import SensorDriver

class StaticIMU(AttitudeEstimator):
    def __init__(self):
        super().__init__()
        self.history=deque(maxlen=16)

    def update(self,stamp,gyro,acceleration,correct_gravity=True):
        super().update(stamp,gyro,acceleration,correct_gravity)
        if (not self.ready or not correct_gravity or np.linalg.norm(gyro)>.12 or
                not 9.45<np.linalg.norm(acceleration)<10.15):
            self.history.clear()
            return
        self.history.append((float(stamp),np.array(acceleration,copy=True)))

    def correction(self,gains,threshold):
        if len(self.history)<16 or not .12<=self.history[-1][0]-self.history[0][0]<=.18:
            return np.zeros(2)
        a=np.stack([v[1] for v in self.history])
        if a.std(0).max()>.09:
            return np.zeros(2)
        x,y,z=a.mean(0)
        gravity=np.rad2deg([np.arctan2(y,z),np.arctan2(-x,np.hypot(y,z))])
        rpy=self.rotation.as_euler('xyz',degrees=True)
        error=gravity-rpy[:2]
        if np.max(np.abs(error))>2.5 or -error[1]<threshold:
            return np.zeros(2)
        roll,pitch,bias=gains
        return np.clip(error*[roll,pitch]+[0,bias],-1.5,1.5)

class GravityDriver(SensorDriver):
    def __init__(self,*,gains=(0.,1.,-.35),threshold=.20,**kwargs):
        super().__init__(**kwargs)
        self.imu=StaticIMU()
        self.gains=gains
        self.threshold=threshold
        self.offsets=[]

    def jump(self):
        if not self.gate():
            raise RuntimeError('entry rejected')
        delta=self.imu.correction(self.gains,self.threshold)
        self.offsets.append(delta.tolist())
        if np.any(delta):
            rpy=self.imu.rotation.as_euler('xyz',degrees=True)
            rpy[:2]+=delta
            self.imu.rotation=Rotation.from_euler('xyz',rpy,degrees=True)
        yield from super().jump()
