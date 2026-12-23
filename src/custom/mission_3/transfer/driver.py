"""Cliff motion player. Inputs are a team policy, the IMU, encoders and a clock."""
import math
from pathlib import Path
import numpy as np
from .policy import JumpPolicy, yaw_of, AttitudeEstimator
from .recovery import calm

LOCATION=Path(__file__).resolve().parent
THRESHOLDS=dict(landing_tilt_deg=25.,landing_gyro_rad_s=.45,landing_joint_speed_rad_s=1.3)

def compensate_delay(k, command, last_sent):
    """Bound the command lead during push-off, flight and initial impact."""
    if last_sent is None or not 96 <= k < 160:
        return command
    # 0.20 of a 50 Hz control interval is 4 ms. Keep the actor's own
    # observation history unmodified while leading the actuator targets.
    out = command + np.clip(.20*(command-last_sent), -.10, .10)
    out[[4, 10]] -= .025
    return out


class Driver:
    def __init__(self, *, delayed=False, handoff=None):
        self.handoff=handoff
        self.delayed=delayed
        self.policy=JumpPolicy(LOCATION/'model/manifest.json')
        self.imu=AttitudeEstimator()
        self.phase='walk'
        self.frame=-1
        self.n=0
        self.walk_ticks=1
    def commands(self,program):
        # Each array gives duration in encoder frames followed by vx, vy, wz.
        for segment in program:
            if segment=='jump':
                yield from self.jump()
            else:
                self.phase='walk'
                self.frame=-1
                count,*v=segment
                if not v:v=[0.,0.,0.]
                if len(v)!=3 or not np.isfinite(v).all() or np.any(np.abs(v)>[.60,.40,.70]):
                    raise ValueError('Invalid velocity')
                while count > 0:
                    yield ('walk',v)
                    # The walking node holds velocity between callbacks. A delayed
                    # encoder must not lengthen a timed approach by that delay.
                    count -= self.walk_ticks

    def gate(self):
        qerr,aerr=self.policy.entry_errors(self.q,self.imu.rotation)
        return (self.imu.ready and qerr<=.12 and aerr<=.14 and
                np.linalg.norm(self.imu.gyro)<=.35 and np.max(abs(self.dq))<=1.)
    def quiet(self):
        return calm(self.imu.gyro,self.dq,self.imu.rotation,THRESHOLDS)
    def action(self,k,prev):
        p=self.policy
        q=self.q+.002*self.dq if self.delayed else self.q
        target=p.step(min(k,len(p.qref)-1),q,self.dq,self.imu.gyro,self.imu.rotation)
        command=target+.14*(target-prev) if self.delayed and prev is not None else target
        if self.delayed and 156<=k<246:
            # Guard against backward rotation after contact using IMU pitch and rate.
            ref=p.recovery.reference[k,0]
            err=(-self.imu.rotation.as_matrix()[2,0]-ref[0])+.125*(self.imu.gyro[1]-ref[1])
            adjust=float(np.clip(.9*(err+.02),-.085,0.))
            command[[4,10]]+=adjust
        if self.handoff is not None:
            command=self.handoff.adjust(k,command,p.default,self.imu.gyro,self.imu.rotation)
        return command,target

    def jump(self):
        p=self.policy
        self.phase='entry'
        if not self.gate():
            raise RuntimeError('entry rejected')
        self.n+=1
        p.reset(yaw_of(self.imu.rotation))
        self.phase='jump'
        stable=0
        prev=None
        last_sent=None
        for k in range(len(p.qref)+150):
            self.frame=k
            if not self.imu.ready or self.imu.rotation.as_matrix()[2,2]<math.cos(math.radians(58)):
                raise RuntimeError('tilt')
            command,prev=self.action(k,prev)
            if self.delayed and self.handoff is not None:
                command=compensate_delay(k, command, last_sent)
                last_sent=command
            # A trained controller may finish the recovery tail once the sensors
            # have been quiet for 30 consecutive frames. Keep the full tail otherwise.
            begin = p.manifest['phases']['settle_start_frame'] if self.handoff else len(p.qref)
            if k>=begin:
                stable=stable+1 if self.quiet() else 0
            ready = stable>=30 and (self.handoff is None or self.handoff.accept(
                k, self.q, self.dq, self.imu.gyro, self.imu.rotation))
            yield ('joint',command)
            if ready:break
        else:raise RuntimeError('landing timeout')
        self.phase='release'
        self.frame=-1
        for _ in range(10):
            yield ('idle',None)
        self.phase='settle'
        stable=0
        for _ in range(138):
            yield ('walk',[0.,0.,0.])
            stable=stable+1 if self.quiet() else 0
            if stable>=30:break
        else:raise RuntimeError('handoff timeout')
