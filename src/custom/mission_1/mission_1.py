#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from mission_api import Mission, MissionResult, run_standalone  # noqa: E402
from custom.common import AutonomousMission
import math


class Mission1(AutonomousMission):
    MISSION = 1

    def __init__(self) -> None:
        super().__init__()

    def run(self) -> MissionResult:
        self.begin(1)
        goal = self.params.get("goal") or self.m1_goal
        self.log(f"[mission 1] goal {goal}, estimated start {self.position()}")
        if goal is None or len(goal)<2 or not all(math.isfinite(float(v)) for v in goal[:2]):
            return self.fail('Mission 1 requires goal [x,y] from the instruction')
        if not self.navigate(float(goal[0]),float(goal[1]),timeout=200.,tolerance=.15):
            return self.fail('Could not reach the requested point')
        return self.result(goal=list(goal[:2]))


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission1))
