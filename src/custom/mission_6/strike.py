"""Independent sensor-conditioned 29-joint one-touch policy. No teacher at inference."""
import numpy as np
from custom.mission_6 import drive, learned_kick as skill


class Strike:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            if int(f['format']) != 2 or tuple(f['joints']) != drive.NAMES:
                raise ValueError('Wrong one-touch model or joint names')
            shapes = dict(v=(13,), bias_deg=(), arrival=(3,), mean=(38,), std=(38,), scale=(29,),
                          reference=(241,29), w0=(64,38), b0=(64,), w1=(64,64), b1=(64,),
                          w2=(29,64), b2=(29,))
            for key, shape in shapes.items():
                x = f[key]
                if x.shape != shape or not np.isfinite(x).all():
                    raise ValueError('Malformed one-touch checkpoint: '+key)
                setattr(self, key, x)
        if (np.any(self.std<=0.) or np.any(self.scale<=0.) or np.any(self.scale>.08)
                or np.any(np.abs(self.reference-drive.REST)>1.65)
                or np.any(self.v<drive.LOW) or np.any(self.v>drive.HIGH)
                or abs(self.bias_deg)>25.):
            raise ValueError('One-touch calibration outside the trained range')
        self.policy = drive.Policy(self.v,float(self.bias_deg),self.arrival)
        self.setup = drive.setup(self.v)

    def predict(self, elapsed, obs):
        if not np.isfinite(elapsed) or not 0. <= elapsed <= self.setup.duration+.1:
            raise ValueError('Invalid swing time')
        if np.shape(obs)!=(38,) or not np.all(np.isfinite(obs)):
            raise ValueError('Invalid sensor packet')
        x=np.clip((obs-self.mean)/self.std,-4.,4.)
        h=np.tanh(self.w0@x+self.b0)
        h=np.tanh(self.w1@h+self.b1)
        correction=np.clip(self.w2@h+self.b2,-3.,3.)*self.scale
        phase=min(240.,elapsed*250.)
        i=min(int(phase),239)
        q=(1.-(phase-i))*self.reference[i]+(phase-i)*self.reference[i+1]
        return q+correction

    def command(self, elapsed, sample):
        obs=skill.observation(elapsed,'left',1.2,*sample,self.setup)
        return self.predict(elapsed,obs)

    @staticmethod
    def landing_support(q):
        """Calibrate ankle support from the measured, settled launch stance."""
        legs = q[:12].reshape(2, 6)
        pitch = -legs[:, [0, 3, 4]].sum(axis=1).mean()
        stagger = q[0] - q[6]
        # A nearly upright, square stance can roll over the toes as the
        # kicking foot lands. With the left foot well ahead, support only
        # that foot to avoid driving the body backwards over the right heel.
        square = np.clip((.07 - abs(stagger)) / .035, 0., 1.)
        forward = square * np.clip((pitch + .022) / .012, 0., 1.)
        left = np.clip((-stagger - .055) / .04, 0., 1.)
        return .10 * np.array([max(forward, left), forward])

    @staticmethod
    def support_curve(times, support):
        """Post-contact adjustment in radians, fully removed before handoff."""
        phase = np.clip(np.minimum((times - .40) / .18, (.86 - times) / .28), 0., 1.)
        return phase[..., None] * support

    def preview(self, elapsed, steps, period):
        """Interpolate the trained swing. Feedback residuals require a new sample."""
        times = elapsed + period * np.arange(1, steps + 1)
        active = times < self.setup.duration
        phase = np.minimum(times[active] * 250., 240.)
        index = np.minimum(phase.astype(int), 239)
        fraction = (phase - index)[:, None]
        poses = np.tile(drive.REST, (steps, 1))
        poses[active] = (1. - fraction) * self.reference[index] + fraction * self.reference[index + 1]
        return poses
