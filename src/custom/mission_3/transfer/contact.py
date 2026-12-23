"""IMU and joint-encoder feedback around landing on the second jump."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from .rebound import DEPENDS, STOP, Landing, ReboundDriver, Selector
from .sensor_balance import observation

MODELS = DEPENDS + ('rebound.npz',)


class Absorb(Landing):
    # First use the incoming orientation as the legs extend, then damp rotation.
    begin = 145
    transitions = (151, 161)


class Recover(Landing):
    # Alternative when the incoming pose was safe, but momentum builds on landing.
    begin = 154
    transitions = (163, 175)


class Contact:
    """Choose at most one short correction, based only on sensed motion."""

    def __init__(self, early, late):
        self.selectors = (early, late)
        self.reset()

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            for name in MODELS:
                if str(data[name]) != sha256((Path(path).parent/name).read_bytes()).hexdigest():
                    raise ValueError('Incompatible second landing model')

            def load_selector(prefix, model):
                control = model(data[prefix+'w'], data[prefix+'reference'])
                return Selector(control, *(data[prefix+k] for k in ('center', 'scale', 'beta', 'cut')))

            return cls(load_selector('absorb_', Absorb), load_selector('recover_', Recover))

    def reset(self):
        self.choice = 0
        self.scores = [None, None]
        for selector in self.selectors:
            selector.control.reset()

    @property
    def peak(self):
        return max(s.control.peak for s in self.selectors)

    def adjust(self, k, cmd, z):
        if not Absorb.begin <= k < STOP:
            return cmd
        if z.shape != (2, 4) or not np.isfinite(z).all():
            raise ValueError('Invalid second landing sensors')
        if not self.choice:
            for i, selector in enumerate(self.selectors):
                if k == selector.control.begin:
                    self.scores[i] = selector.score(z)
                    if self.scores[i] >= selector.cut:
                        self.choice = i+1
                    break
        if self.choice:
            return self.selectors[self.choice-1].control(k, cmd, z)
        return cmd


class ContactDriver(ReboundDriver):
    def __init__(self, *, contact, allow_early=True, **kwargs):
        super().__init__(**kwargs)
        self.second_landing = contact
        self.begin_landing = Absorb.begin if allow_early else Recover.begin

    def action(self, k, prev):
        if k == 0:
            self.second_landing.reset()
        cmd, target = super().action(k, prev)
        if self.delayed and self.n == 2 and self.begin_landing <= k < STOP:
            z = observation(self.q, self.dq, self.imu.gyro, self.imu.rotation)
            cmd = self.second_landing.adjust(k, cmd, z)
        return cmd, target
