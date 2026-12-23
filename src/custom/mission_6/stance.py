"""Small outward swing-foot adjustment for the last approach in simulated M6."""
import math

import numpy as np

from custom.mission_6.contact import toe_position

TOPIC = '/haic/m6/prepare_stance'


def widen_swing(target, q, down):
    """Keep the planted leg unchanged. Opposite ankle roll preserves sole angle."""
    if down is None or not np.isfinite(down).all() or down[2] > -.98:
        return target
    rp = (math.atan2(-down[1], -down[2]), math.atan2(down[0], math.hypot(*down[1:])))
    left = toe_position(q, 'left', rp)
    right = toe_position(q, 'right', rp)
    width, height = (left-right)[1:]
    if not (.13 < width < .237 and .007 < abs(height) < .105):
        return target
    # Taper near touchdown and never move a hip by more than two degrees.
    offset = min(.034, 1.25*(.237-width))*min(1., (abs(height)-.007)/.014)
    hip = 1 if height > 0 else 7
    adjusted = target.copy()
    adjusted[hip] += math.copysign(offset, height)
    adjusted[hip+4] -= math.copysign(offset, height)
    return adjusted
