#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from mission_api import Mission, MissionResult, run_standalone  # noqa: E402
from custom.common import AutonomousMission
from custom.geometry import PITS
from custom.navigation import ArenaGrid
import time


def course_route():
    """Plan within the floor shared by all orders of the public gap widths."""
    widths = (0.35, 0.50, 0.65, 0.75, 0.85)
    north_edge, landing_width = 20.75, 1.15
    west, east = 6.075, 12.425
    envelope = []
    for index, (x_min, x_max, _, _) in enumerate(PITS):
        start = north_edge - landing_width * (index + 1)
        south = start - sum(widths[-(index + 1):])
        north = start - sum(widths[:index])
        envelope.append((x_min, x_max, round(south, 2), round(north, 2)))

    route = [(west, 20.125)]
    side, far_side = west, east
    for previous_gap, next_gap in zip(envelope, envelope[1:]):
        y = (previous_gap[2] + next_gap[3]) / 2
        route.extend(((side, y), (far_side, y)))
        side, far_side = far_side, side
    route.extend(((west, 11.375), (12.4, 11.375)))
    return envelope, route


class Mission3(AutonomousMission):
    MISSION = 3
    ROUTE = 'adaptive'  # Three jumps and two measured walks along the east side.

    def __init__(self) -> None:
        super().__init__()

    def run(self) -> MissionResult:
        self.begin(3)
        if self.ROUTE != 'walk':
            if self.ROUTE == 'adaptive':
                from custom.mission_3.transfer.crossing import Crossing as Player
            elif self.ROUTE == 'hybrid_support':
                from custom.mission_3.transfer.support_player import Player
            elif self.ROUTE == 'hybrid_brake':
                from custom.mission_3.transfer.rotation_player import Player
            else:
                from custom.mission_3.transfer.ros_player import Player
            if not self.navigate(13.75, 20.125, yaw=3.14159265, tolerance=.05, timeout=180.):
                return self.fail('Could not align with the cliff entrance')
            if self.ROUTE == 'adaptive':
                return Player(self, self.ROUTE, isolated=True).play()
            return Player(self, self.ROUTE).play()
        envelope, route = course_route()
        # The two narrowest shared bands are 0.40 m wide. Follow their
        # centres and keep the standard wall clearance outside the course.
        course_grid = ArenaGrid(radius=.20, pits=envelope)
        deadline=time.monotonic()+700.
        while time.monotonic()<deadline:
            respawns=self.respawns
            if not self.navigate(13.70,20.125,timeout=180.):
                return self.fail('Could not reach the cliff entrance')
            if not self.navigate(12.35,20.125,timeout=25.):
                if self.respawns>respawns:continue
                return self.fail('Could not enter the cliff course')
            ok = self._traverse(route, course_grid, respawns)
            if ok and self.navigate(13.65,11.375,timeout=30.):
                return self.result(respawns=self.respawns)
            if self.respawns==respawns:
                return self.fail('Cliff route blocked or localisation lost')
            # Return via the entrance after a public respawn event.
        return self.fail('Cliff course time budget exhausted')

    def _traverse(self, route, course_grid, respawns):
        outside_grid, outside_speed = self._grid, self.navigation_speed
        self._grid, self.navigation_speed, self.course_only = course_grid, .27, True
        try:
            for point in route:
                if self.respawns > respawns or not self.navigate(*point, timeout=65., tolerance=.08):
                    return False
            return True
        finally:
            self._grid, self.navigation_speed, self.course_only = outside_grid, outside_speed, False


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission3))
