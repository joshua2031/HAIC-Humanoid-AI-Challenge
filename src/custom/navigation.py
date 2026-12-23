"""Clearance-aware A* and LiDAR registration, independent of ROS for testing."""
from __future__ import annotations

import heapq
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from custom.geometry import WALLS, PITS, nearest_segments, transform2, wrap


def register_scan(points, predicted, previous_world=None):
    """ICP warm start followed by robust registration to public structural walls."""
    points = np.asarray(points, float)[::max(1, len(points)//900)]
    pose = np.asarray(predicted, float).copy()
    if len(points) < 30:
        return pose, float('inf')
    if previous_world is not None and len(previous_world) >= 30:
        tree = cKDTree(previous_world)
        for _ in range(5):
            world = transform2(points, pose)
            distance, ids = tree.query(world)
            good = distance < .45
            if good.sum() < 25:
                break
            source, target = points[good], previous_world[ids[good]]
            fit = least_squares(lambda p: (transform2(source, p)-target).ravel(), pose,
                                loss='huber', f_scale=.06, max_nfev=10)
            delta = fit.x-pose
            if np.linalg.norm(delta[:2]) > .35 or abs(wrap(delta[2])) > .22:
                break
            pose = fit.x
    for _ in range(6):
        world = transform2(points, pose)
        closest, distances = nearest_segments(world)
        good = (distances < .55) & (distances > 1e-7)
        if good.sum() < 25:
            break
        # Point-to-line residual permits tangential motion along long walls.
        # Point-to-point residual would anchor arbitrary wall sample positions
        # and converge very slowly to the correct heading in a long corridor.
        source, target = points[good], closest[good]
        normals = (world[good]-target)/distances[good,None]
        fit = least_squares(lambda p: np.sum((transform2(source,p)-target)*normals,axis=1), pose,
                            loss='cauchy', f_scale=.045, max_nfev=12)
        delta = fit.x-pose
        pose += np.clip(delta, [-.12, -.12, -.06], [.12, .12, .06])
    pose[2] = wrap(pose[2])
    _, d = nearest_segments(transform2(points, pose))
    return pose, float(np.median(d[d < .4])) if np.any(d < .4) else float('inf')


class ArenaGrid:
    def __init__(self, resolution=.10, radius=.36, *, pits=PITS):
        self.resolution, self.radius = float(resolution), float(radius)
        self.origin = np.array([5., -.5])
        self.shape = (275, 190)  # y, x; fixed arena bounds plus a border
        yy, xx = np.indices(self.shape)
        self.xy = np.stack([xx, yy], axis=-1)*self.resolution+self.origin
        x, y = self.xy[..., 0], self.xy[..., 1]
        free = ((x > 5.5) & (x < 23) & (y > 0) & (y < 21))
        free |= ((x > 13) & (x < 18) & (y >= 21) & (y < 26))
        flat = self.xy.reshape(-1, 2)
        _, d = nearest_segments(flat)
        blocked = ~free | (d.reshape(self.shape) < .055)
        for x0, x1, y0, y1 in pits:
            blocked |= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        # At y=21 the cliff floor ends at 20.75; published safe approach is below.
        blocked |= (x < 13) & (y > 20.75)
        self.base_blocked = blocked
        self.obstacles = {}

    def cell(self, xy):
        q = np.rint((np.asarray(xy)-self.origin)/self.resolution).astype(int)
        return int(q[1]), int(q[0])

    def point(self, cell):
        return self.origin + np.array([cell[1], cell[0]])*self.resolution

    def observe(self, points, now):
        for point in points:
            cell = self.cell(point)
            if 0 <= cell[0] < self.shape[0] and 0 <= cell[1] < self.shape[1]:
                self.obstacles[cell] = now
        self.obstacles = {p: t for p, t in self.obstacles.items() if now-t < 4.}

    def costmap(self, now, dynamic=True, *, course_only=False):
        blocked = self.base_blocked.copy()
        if dynamic:
            for cell, stamp in self.obstacles.items():
                if now-stamp < 4.:
                    blocked[cell] = True
        clearance = distance_transform_edt(~blocked)*self.resolution
        occupied = clearance < self.radius
        if course_only:
            x,y = self.xy[...,0],self.xy[...,1]
            occupied |= (x > 13.) | (x < 5.5) | (y < 10.75) | (y > 20.75)
        return occupied, clearance

    def plan(self, start, goal, now=0., dynamic=True, course_only=False):
        occupied, clearance = self.costmap(now, dynamic, course_only=course_only)
        start, goal = self.cell(start), self.cell(goal)
        def valid(c):
            return 0 <= c[0] < self.shape[0] and 0 <= c[1] < self.shape[1]
        if not valid(start) or not valid(goal):
            return []
        # Allow escape from numerical inflation at the robot's measured centre.
        occupied[start] = False
        if occupied[goal]:
            return []
        frontier = [(0., start)]
        parent, distance = {start: None}, {start: 0.}
        directions = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
        while frontier:
            _, current = heapq.heappop(frontier)
            if current == goal:
                cells = []
                while current is not None:
                    cells.append(current); current = parent[current]
                return [self.point(c) for c in cells[::-1]]
            for dy, dx in directions:
                nxt = current[0]+dy, current[1]+dx
                if not valid(nxt) or occupied[nxt]:
                    continue
                if dy and dx and (occupied[current[0]+dy,current[1]] or occupied[current[0],current[1]+dx]):
                    continue
                cost = distance[current]+math.hypot(dx,dy)*(1.+.10/max(clearance[nxt], .05))
                if cost >= distance.get(nxt, math.inf):
                    continue
                distance[nxt], parent[nxt] = cost, current
                h = math.hypot(nxt[0]-goal[0],nxt[1]-goal[1])
                heapq.heappush(frontier,(cost+h,nxt))
        return []
