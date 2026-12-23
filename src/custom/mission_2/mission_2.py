#!/usr/bin/env python3
"""Locate just the requested cone, stopping on the first reliable RGB-D match."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import time

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.common import AutonomousMission
from custom.perception import RGBDPerception
from mission_api import MissionResult, run_standalone

CONE_SITES = (14.0, 15.5, 17.0)
# The wide view at the opening covers more of the two side cones.
VIEW = (15.5, 21.70)


def target_in_frame(items, color):
    """One image contributes at most one vote. Reject competing locations."""
    sites = {}
    for obj in items:
        d = obj.detection
        if d.label != color:
            continue
        x, y, z = obj.xyz
        site = min(CONE_SITES, key=lambda sx: abs(x-sx))
        if not (abs(x-site) <= .56 and 24.16 <= y <= 25.28 and .075 < z < 1.0):
            continue
        if site not in sites or sites[site].detection.area < d.area:
            sites[site] = obj
    if len(sites) != 1:
        return None
    site, obj = next(iter(sites.items()))
    x, y, z = obj.xyz
    strong = (obj.detection.area >= 210 and abs(x-site) <= .32
              and abs(y-24.8) <= .40 and .12 < z < .85)
    return site, obj.xyz, strong


class Mission2(AutonomousMission):
    MISSION = 2

    def _search(self, vision, color, generation):
        deadline = time.monotonic() + 165.
        observations = []
        previous = None
        for turn, offset in enumerate((0., .35, -.35, .60, -.60, 0.)):
            remaining = deadline-time.monotonic()
            if self.respawns != generation or remaining <= 0:
                break
            ok = self.navigate(*VIEW, yaw=math.pi/2+offset,
                               timeout=min(remaining, 120. if turn == 0 else 15.))
            if not ok:
                continue
            for _ in range(2):
                # cones() requests a distinct, time-matched RGB/depth pair.
                visible = target_in_frame(vision.cones(color, timeout=1.5), color)
                if self.respawns != generation:
                    return None
                if visible is None:
                    continue
                site, xyz, strong = visible
                observations.append(list(xyz))
                consistent = (previous is not None and previous[0] == site
                              and math.dist(previous[1][:2], xyz[:2]) < .28)
                if strong or consistent:
                    reason = 'single_rgbd' if strong else 'repeated_rgbd'
                    return site, observations, turn, reason
                previous = (site, xyz)
        return None

    def run(self) -> MissionResult:
        try:
            self.begin(2)
            color = str(self.params.get("color") or self.m2_color or "").lower()
            if color not in {"green", "blue", "orange"}:
                raise ValueError("mission 2 needs the instruction's green/blue/orange colour")
            for _ in range(3):
                generation = self.respawns
                match = self._search(RGBDPerception(self), color, generation)
                if generation == self.respawns:
                    if match is None:
                        raise RuntimeError(f"no reliable {color} cone in the RGB-D scan")
                    site, observations, turns, reason = match
                    self.log(f"[mission 2] {color} x={site:.2f} {reason} extra_turns={turns}")
                    arrived = self.navigate(site, 24.05, yaw=math.pi/2, timeout=60, tolerance=.07)
                    if generation == self.respawns:
                        if not arrived:
                            raise RuntimeError("could not stop in the cone's target square")
                        return self.result(color=color, detected_cone=[site, 24.8],
                                           observations=observations, extra_turns=turns,
                                           detection_reason=reason)
                if not self.wait_for_restart(time.monotonic()+12.):
                    break
            raise RuntimeError("no stable cone layout after respawn")
        finally:
            self.stop()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission2))
