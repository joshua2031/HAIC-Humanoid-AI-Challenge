"""Set the final straight-walk duration from LiDAR and measured travel per turn."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .clearance import ExitGait, in_exit_area


class StrideGait(ExitGait):
    def __init__(self, path):
        path = Path(path)
        source = path.parent/'clearance.json'
        super().__init__(source)
        cfg = json.loads(path.read_text())
        self.travel = np.asarray(cfg['travel'], dtype=float)
        if (cfg['gait'] != sha256(source.read_bytes()).hexdigest()
                or self.travel.shape != (3,) or not np.isfinite(self.travel).all()
                or np.min(self.travel) < 1. or np.max(self.travel) > 2.1):
            raise ValueError('Invalid exit travel model')

    def route(self, pose):
        if (pose is None or np.shape(pose) != (3,) or not np.isfinite(pose).all()
                or not in_exit_area(*pose)):
            return self.default
        index = self.index(pose)
        turn, straight, stop = self.actions[index]
        # At 50 Hz, each extra frame commands vx/50 metres of travel.
        error = 13.45 - (pose[0] + self.travel[index])
        frames = int(np.clip(round(straight[0] + error*50 / straight[1]), 76, 120))
        return [turn, [frames, *straight[1:]], stop]
