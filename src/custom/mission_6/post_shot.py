"""Fresh RGB-D observations after contact, including balls against the net."""
from __future__ import annotations

import math

import cv2
import numpy as np

from custom.perception import Detection, ball_detections, ball_size_consistent, floor_relative_height
from custom.mission_6.mission_6 import full_ball


def in_goal(xy):
    return 6.82 <= xy[0] <= 11.68 and .66 <= xy[1] <= 1.96


def panel_candidates(frame, heights):
    """Separate the 22 cm black-and-white sphere from joined net/post contours."""
    rgb, z, k = frame.rgb, frame.depth, frame.intrinsic
    dark = (rgb.max(axis=2) < 55) & (heights > .015) & (heights < .25)
    count, _, boxes, centers = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    # Only examine the largest patches. A single black patch or white line
    # has neither the expected spread of panels nor a rounded depth profile.
    seen = []
    for index in sorted(range(1, count), key=lambda i: -boxes[i, 4])[:24]:
        if boxes[index, 4] < 5:
            break
        u, v = np.rint(centers[index]).astype(int)
        depth = z[v, u]
        if not .7 < depth < 8.:
            continue
        r = .11*k[0, 0]/(depth+.08)
        if any(math.hypot(u-x, v-y) < 1.25*r for x, y in seen):
            continue
        size = math.ceil(2.15*r)
        x0, y0 = max(0, u-size), max(0, v-size)
        area = np.s_[y0:v+size+1, x0:u+size+1]
        rows, cols = np.where(dark[area] & (np.abs(z[area]-depth) < .13))
        if len(rows) < .22*r*r or min(np.ptp(rows), np.ptp(cols)) < 1.25*r:
            continue
        x = int(x0 + (cols.min()+cols.max())/2)
        y = int(y0 + (rows.min()+rows.max())/2)
        rad = round(r)
        box = (x-rad, y-rad, 2*rad+1, 2*rad+1)
        if min(x-rad, y-rad) <= 1 or x+rad >= z.shape[1]-2 or y+rad >= z.shape[0]-2:
            continue
        patch = np.s_[y-rad:y+rad+1, x-rad:x+rad+1]
        i, j = np.ogrid[-rad:rad+1, -rad:rad+1]
        rho2 = (i*i+j*j)/(r*r)
        disk = rho2 < .78
        colors = rgb[patch][disk]
        if (np.mean(dark[patch][disk]) < .09 or
                np.mean((colors.min(axis=1) > 105) & (np.ptp(colors, axis=1) < 55)) < .22):
            continue
        depths = z[patch]
        core = np.median(depths[rho2 < .09])
        edge = np.median(depths[disk & (rho2 > .50)])
        if not .011 < edge-core < .090:
            continue
        seen.append((x, y))
        yield Detection('ball', (x, y), box, math.pi*r*r, .95)


def observe(vision, expected, timeout):
    frame = vision.frame(timeout=timeout, fresh=True)
    if frame is None:
        return None
    transform = vision._transform(frame)
    if transform is None:
        return None
    h, frame.floor_plane = floor_relative_height(frame.depth, frame.intrinsic, transform)
    ordinary = ball_detections(frame.rgb, (h > .035) & (h < .40))
    choices = []
    for d in [*panel_candidates(frame, h), *ordinary]:
        if not ball_size_consistent(frame, d):
            continue
        item = vision.world(frame, d, transform)
        if not full_ball(item):
            continue
        x, y, z = item.xyz
        height = z - np.dot(frame.floor_plane, [x, y, 1.])
        if not (5.9 <= x <= 12.7 and .45 <= y <= 9.9 and .04 <= height <= .22):
            continue
        # The goal frame itself can pass the generic contour test. Require
        # the dark panels and curved surface here, even on repeated frames.
        if y < 3.05 and d in ordinary:
            continue
        cost = 1.-d.confidence + (0. if expected is None else .18*math.dist(expected, (x, y)))
        choices.append((cost, item))
    return min(choices, key=lambda p: p[0])[1] if choices else None


class MotionTrack:
    """Short constant-velocity prediction for association, never for scoring."""
    def __init__(self):
        self.samples = []
        self.velocity = np.zeros(2)

    def predict(self, now):
        if not self.samples or now is None:
            return None
        stamp, xy = self.samples[-1]
        dt = now-stamp
        return xy+self.velocity*dt if 0. <= dt <= .8 else None

    def settled(self, stamp, item):
        if not full_ball(item) or not np.isfinite(stamp):
            return False
        xy = np.asarray(item.xyz[:2])
        if not np.isfinite(xy).all():
            return False
        if self.samples:
            last, prev = self.samples[-1]
            dt = stamp-last
            if dt <= 0.:
                return False
            if dt > .8 or math.dist(xy, prev) > .20+4.*dt:
                self.samples.clear()
                self.velocity[:] = 0.
            else:
                self.velocity = .6*(xy-prev)/dt + .4*self.velocity
        self.samples.append((stamp, xy))
        self.samples = self.samples[-4:]
        goal = in_goal(xy)
        n = 3 if goal else 2
        window = self.samples[-n:]
        return (len(window) == n and stamp-window[0][0] >= (.52 if goal else .23)
                and np.linalg.norm(self.velocity) <= .18
                and all(math.dist(point, xy) <= .065 and in_goal(point) == goal
                        for _, point in window))
