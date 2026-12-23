"""Left instep shot. Learned motion parameters and the team's residual actor."""
from dataclasses import dataclass
import math
import numpy as np

from custom.mission_6 import kick, learned_kick as skill

NAMES = kick.LEGS + ('waist_yaw_joint','waist_roll_joint','waist_pitch_joint') + tuple(
    f'{side}_{joint}_joint' for side in ('left', 'right')
    for joint in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
                  'wrist_roll', 'wrist_pitch', 'wrist_yaw'))
REST = np.array([*kick.REST[:12], 0.,0.,0., .35,.18,0.,.87,0.,0.,0., .35,-.18,0.,.87,0.,0.,0.])
IDX = [NAMES.index(n) for n in kick.NAMES]
LOW = np.array([.325,.065,.82,-.16,.05,-.10,-.31,.20,-.20,-.19,-.22,-.24,-.18])
HIGH = np.array([.410,.128,1.14,.24,.36,.27,.22,1.23,.20,.11,.14,.20,.18])


def setup(v):
    return skill.Setup(v[0], v[1]-kick.lateral('left'), 0., v[2])


def target(v, elapsed, setup, raw):
    """29 angle targets at the measured phase, including the supporting ankle."""
    _, _, speed, back, hip, knee, ankle, arms, lean, plant, catch, bend, torso = v
    phase = elapsed * speed
    def bump(a,b,c):
        u=max(0.,min((phase-a)/(b-a),(c-phase)/(c-b),1.))
        return u*u*(3.-2.*u)
    q = REST.copy()
    q[IDX] = skill.target(raw, elapsed, 'left', 1.2, setup)
    load, swing = bump(.11,.236,.32), bump(.24,.338,.45)
    q[0] += .25*back*load - hip*swing
    q[3] += back*load - knee*swing
    q[4] += ankle*swing
    spread = bump(0.,.27,.63)*arms
    q[16] += .55*spread
    q[23] -= .55*spread
    q[15] += (.38*swing-.4*load)*arms
    q[22] += (-.51*swing+.29*load)*arms
    q[12] += (.16*load-.14*swing)*arms
    q[14] += lean*bump(.05,.29,.51)
    q[10] += plant*bump(0.,.22,.42)
    landing = bump(.32,.54,.82)
    q[[4,10]] += catch*landing
    q[[0,6]] += bend*landing
    q[14] += torso*landing
    return q


@dataclass(frozen=True)
class Policy:
    v: np.ndarray
    bias_deg: float
    arrival: np.ndarray

    @classmethod
    def load(cls, path, actor_sha):
        import json
        data = json.loads(path.read_text())
        if data['format'] != 1 or data['actor_sha256'] != actor_sha:
            raise ValueError('Incompatible direct-shot checkpoint')
        v = np.asarray(data['v'], float)
        clock = np.asarray(data['arrival'], float)
        bias = float(data['bias_deg'])
        if (v.shape != LOW.shape or clock.shape != (3,) or not abs(bias) <= 25.
                or not np.isfinite(v).all() or np.any(v<LOW) or np.any(v>HIGH)
                or not np.isfinite(clock).all()):
            raise ValueError('Invalid direct-shot checkpoint')
        p = cls(v, bias, clock)
        times = p.travel(np.linspace(2.,7.,16))
        if times[0]<.35 or times[-1]>3.8 or min(np.diff(times))<=0.:
            raise ValueError('Invalid flight calibration')
        return p

    def travel(self, distance):
        a,b,c = self.arrival
        return a+distance*(b+c*distance)

    def aim(self, ball):
        # Offset toward the nearer side of the mouth, with room for yaw errors.
        x,y = ball
        goal = 8.65 if x < 9.25 else 9.85
        yaw = math.atan2(1.96-y,goal-x)-math.radians(self.bias_deg)
        return goal, yaw

    def clearance(self, fit, ball, goal, launch):
        # Evaluate the entire strip swept by the goalkeeper, with +/- 240 ms
        # scatter on predicted ball arrival. The sinusoid comes from RGB-D.
        from custom.mission_6.goal_timing import OMEGA, CENTRE
        x,y = ball
        strip = np.linspace(3.08,2.12,10)
        path = x+(goal-x)*(y-strip)/(y-1.96)
        flight = self.travel(np.hypot(path-x, y-strip))
        t = np.asarray(launch)[...,None,None]+flight+np.linspace(-.24,.24,9)[:,None]
        keeper = CENTRE+fit[0]*np.sin(OMEGA*t)+fit[1]*np.cos(OMEGA*t)
        return np.min(np.abs(keeper-path),axis=(-2,-1))-.35-.11-.18

    def delay(self, fit, ball, goal, now, remaining):
        if fit is None or remaining<=.23:
            return None
        delays = np.arange(.14,min(3.14,remaining-.08),.025)
        gaps = self.clearance(fit,ball,goal,now+delays)
        i = np.argmax(gaps-.026*delays)
        return float(delays[i]) if gaps[i]>=0. else None
