"""Local path following for the G1. No simulator state or mission targets."""
from __future__ import annotations

import math

import numpy as np

from custom.geometry import DOOR_CENTRES, NORTH_OPENING, near_door, nearest_segments, rotation2, wrap


# Keep margin below robot.yaml. The bundled policy also slews all three axes.
CRUISE = .54
TURN = .62
STALE = .65


def ramp(x, lo, hi):
    t = min(1., max(0., (x-lo)/(hi-lo)))
    return t*t*(3.-2.*t)


def segment_cells(grid, a, b):
    """Sample every half cell, including both neighbours of diagonal steps."""
    n = max(1, math.ceil(np.linalg.norm(b-a)*2/grid.resolution))
    cells = np.rint((np.linspace(a, b, n+1)-grid.origin)/grid.resolution).astype(int)
    cols, rows = cells.T
    if (rows.min() < 0 or cols.min() < 0 or rows.max() >= grid.shape[0]
            or cols.max() >= grid.shape[1]):
        return None
    return (np.concatenate((rows, rows[1:], rows[:-1])),
            np.concatenate((cols, cols[:-1], cols[1:])))


def segment_clear(occupied, grid, a, b):
    cells = segment_cells(grid, a, b)
    return cells is not None and not occupied[cells].any()


def obstructed(obstacles, xy, velocity, width, length=.66):
    speed = np.linalg.norm(velocity)
    if not len(obstacles) or speed < .01:
        return False
    direction = velocity/speed
    points = obstacles-xy
    ahead = points@direction
    cross = points[:, 1]*direction[0]-points[:, 0]*direction[1]
    return bool(np.any((ahead > .04) & (ahead < length) & (np.abs(cross) < width)))


def can_back_out(pose, goal, door_y, grid, occupied):
    """Only reverse along the centre of the observed opening from inside a room."""
    return (18.05 < pose[0] < 19.0 and abs(pose[1]-door_y) < .23
            and abs(pose[2]) < .57 and (goal[0] <= 17.52 or abs(goal[1]-door_y) > 2.)
            and segment_clear(occupied, grid, pose[:2], np.array([17.38, door_y])))


class DoorExit:
    def __init__(self, doors):
        self.doors = doors
        self.checked = False
        self.door = None

    @staticmethod
    def in_corridor(xy):
        return 13.4 <= xy[0] <= 19.05 and .45 < xy[1] < 20.55

    def cancel(self):
        self.door = None

    def command(self, robot, pose, goal, occupied, now):
        if not self.checked:
            self.checked = True
            door = min(self.doors, key=lambda y: abs(pose[1]-y))
            if can_back_out(pose, goal, door, robot._grid, occupied):
                self.door = door
                self.started = now
                robot.log(f'[navigation] reverse from door y={door:.2f}')
        if self.door is None:
            return None
        # Keep facing the room until shoulders have cleared both jambs.
        dy = self.door-pose[1]
        if (pose[0] <= 17.52 or abs(dy) >= .235 or abs(pose[2]) >= .62
                or now-self.started > 7. or not segment_clear(
                    occupied, robot._grid, pose[:2], np.array([17.38, self.door]))):
            robot.log(f'[navigation] end door reverse xy={pose[:2].round(3).tolist()}')
            self.cancel()
            return 0., 0., 0.
        along = -min(.285, max(.145, (pose[0]-17.40)*.8))
        world = np.array([along, np.clip(1.15*dy, -.095, .095)])
        body = rotation2(pose[2]).T@world
        return (float(body[0]), float(np.clip(body[1], -.145, .145)),
                float(np.clip(-1.3*pose[2], -.38, .38)))


class DoorRecovery:
    """Leave a doorway's safety margin without removing any obstacle cells."""
    def __init__(self):
        self.blocked = self.started = None
        self.attempts = 0

    def command(self, robot, pose, clearance, obstacles, now):
        grid, xy = robot._grid, pose[:2]
        if robot.course_only or not near_door(xy):
            self.blocked = self.started = None
            return None
        space = clearance[grid.cell(xy)]
        if self.started is None:
            if space >= grid.radius or self.attempts >= 2:
                self.blocked = None
                return None
            if self.blocked is None:
                self.blocked = now
            if now-self.blocked < 2.:
                return None
        elif now-self.started >= 2.4 or space >= grid.radius+.06:
            self.started = self.blocked = None
            robot.log(f'[navigation] end door recovery xy={xy.round(3).tolist()}')
            return (0., 0., 0.)

        # Only a static jamb may explain the intrusion. A new obstacle, poor
        # registration or a stale scan forbids even this slow translation.
        data = robot._localization or {}
        if (now-robot._localization_wall > .30 or data.get('scan_time') is None
                or data.get('fit_m') is None or not 0 <= data['fit_m'] < .10
                or not np.linalg.norm(data.get('attitude_rp', [np.inf])) < .18):
            return (0., 0., 0.)
        nearest, dist = nearest_segments(xy[None, :])
        if not (.20 <= space and .22 <= dist[0] < .53):
            return (0., 0., 0.)
        direction = (xy-nearest[0])/dist[0]
        target = nearest[0]+.54*direction
        cells = segment_cells(grid, xy, target)
        if (cells is None or clearance[cells].min() < space-1.e-6
                or clearance[grid.cell(target)] < grid.radius+.04
                or obstructed(obstacles, xy, direction, robot.obstacle_half_width)):
            return (0., 0., 0.)
        # Check continuous wall distance as well as the quantized map. Never
        # allow this exception to cross a buffered LiDAR return.
        points = np.linspace(xy, target, 15)
        if np.any(np.diff(nearest_segments(points)[1]) <= 0.):
            return (0., 0., 0.)
        if grid.obstacles:
            hits = np.array([grid.point(cell) for cell in grid.obstacles])
            if np.any(np.linalg.norm(hits[:, None]-points, axis=2) < grid.radius):
                return (0., 0., 0.)
        if self.started is None:
            self.started = now
            self.attempts += 1
            robot.log(f'[navigation] door recovery xy={xy.round(3).tolist()}')
        body = rotation2(pose[2]).T @ (min(.15, robot.navigation_speed)*direction)
        return float(body[0]), float(body[1]), 0.


def sensor_limit(data, age):
    """A fresh, well registered scan and a level pelvis are needed for full speed."""
    attitude = data.get('attitude_rp')
    fit = data.get('fit_m')
    limit = CRUISE if attitude is not None and fit is not None else .49
    if attitude is not None:
        tilt = math.hypot(*attitude)
        if not math.isfinite(tilt) or tilt >= .30:
            return 0.
        limit = min(limit, CRUISE-.32*ramp(tilt, .09, .21))
    if fit is not None:
        if not math.isfinite(fit) or fit >= .20:
            return 0.
        limit = min(limit, CRUISE-.32*ramp(fit, .055, .14))
    if age >= STALE:
        return 0.
    return min(limit, CRUISE-.32*ramp(age, .34, STALE))


class Steering:
    """State for a single uninterrupted stretch of walking."""
    def __init__(self):
        self.turn = 0.
        self.speed = 0.
        self.last = None

    def yaw_rate(self, error, limit=TURN, *, aligning=False):
        # Keep the same turn across the +/-pi seam despite gait sway.
        if abs(error) > math.pi-.28 and self.turn*error < 0.:
            error = math.copysign(abs(error), self.turn)
        if abs(error) < (.075 if aligning else .055):
            self.turn = 0.
        else:
            floor = .14 if aligning else 0.
            self.turn = math.copysign(min(limit, max(floor, 1.60*abs(error))), error)
        return self.turn

    def command(self, pose, target, distance, final_yaw, space, limit, now, course):
        delta = target-pose[:2]
        bearing = math.atan2(delta[1], delta[0])
        heading = wrap(bearing-pose[2])
        # Distance to the nearest occupied cell includes the robot's radius.
        # Slow down before the narrow part of the segment, even when aligned.
        room = ramp(space, .42, .90)
        cruise = min(limit, .24 + (CRUISE-.24)*room)
        rate = min(TURN, .39+.23*room, .32+.8*limit)
        if course:
            cruise = min(cruise, .27)
            rate = min(rate, .42)
        # At a visible endpoint translate in the goal direction and turn the
        # camera at the same time. Do not chase the bearing of a point underfoot.
        docking = final_yaw is not None and distance < .65 and not course
        if docking:
            error = wrap(final_yaw-pose[2])
            speed = min(cruise, .22, max(.12, .72*distance))
            rate = min(rate, .48)
        else:
            error = heading
            speed = min(cruise, max(.12, .75*distance))
            speed *= 1.-ramp(abs(heading), .12, .93)
            if speed < .10:
                speed = 0.
        # Limit acceleration on departure and after a turn. Never delay braking.
        dt = .05 if self.last is None else min(.15, max(0., now-self.last))
        self.last = now
        self.speed = min(speed, max(.12, self.speed+.82*dt))
        vx = self.speed*math.cos(heading)
        vy = self.speed*math.sin(heading)
        lateral = .16 if docking else (.08 if course else .12)
        vx = max(-.12, vx)
        vy = max(-lateral, min(lateral, vy))
        return vx, vy, self.yaw_rate(error, rate)


def shorten_detour(grid, occupied, clearance, path, near, xy, goal):
    """Replace a redundant bend only after the entire new line is visible."""
    # The old route may remain passable long after the hit that caused a
    # diversion has expired. Disregard small gains from the grid's stair steps.
    if len(path)-near < 12:
        return None
    route = path[near:].copy()
    route[0], route[-1] = xy, goal
    lengths = np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))
    for idx in range(len(route)-1, 10, -10):
        direct = float(np.linalg.norm(route[idx]-xy))
        if lengths[idx-1]-direct < max(.60, .12*direct):
            continue
        cells = segment_cells(grid, xy, route[idx])
        if cells is None or occupied[cells].any() or clearance[cells].min() < .60:
            continue
        # Keep the ordinary short preview and live collision checks.
        count = max(1, math.ceil(direct/grid.resolution))
        line = np.linspace(xy, route[idx], count+1)
        return np.vstack((line, route[idx+1:]))
    return None


def preview(grid, occupied, clearance, path, near, xy, goal, course):
    """Return only a visible waypoint, clearance along the chord and endpoint flag."""
    # Recheck the original route as well as any shortcut. New LiDAR hits on
    # the next metre must stop the robot before it attempts to steer around.
    local = path[near:near+11]
    cols, rows = np.rint((local-grid.origin)/grid.resolution).astype(int).T
    if (occupied[rows, cols].any() or occupied[rows[1:], cols[:-1]].any()
            or occupied[rows[:-1], cols[1:]].any()):
        return None
    # Short horizon on the cliff. In the open, average out A* staircase turns.
    steps = 3 if course else 13
    for idx in range(min(near+steps, len(path)-1), near-1, -1):
        last = idx == len(path)-1
        target = goal if last else path[idx]
        if np.linalg.norm(target-xy) < .045:
            continue
        cells = segment_cells(grid, xy, target)
        if cells is None or occupied[cells].any():
            continue
        space = float(clearance[cells].min())
        # Never shave the inside of a corner at the edge of the inflated wall.
        if not course and idx-near > 4 and space < .50:
            continue
        return target, space, last
    return None


def recover(robot, pose, clearance, clock):
    """Back toward increasing clearance. None invalidates the pre-recovery pose."""
    grid = robot._grid
    axes = rotation2(pose[2])
    cells = segment_cells(grid, pose[:2], pose[:2]-.28*axes[:, 0])
    if cells is None:
        return False
    initial = clearance[grid.cell(pose[:2])]
    if (clearance[cells].min() < min(.26, initial-.01)
            or clearance[grid.cell(pose[:2]-.28*axes[:, 0])] < initial+.04):
        return False
    robot.log('[navigation] checked short reverse after contact')
    start = clock.monotonic()
    generation = robot.respawns
    while clock.monotonic()-start < 2.2:
        raw = robot.position()
        data = robot._localization or {}
        obstacles = np.asarray(data.get('obstacles', []), float).reshape(-1, 2)
        if (raw is None or generation != robot.respawns
                or not sensor_limit(data, clock.monotonic()-robot._localization_wall)
                or obstructed(obstacles, raw[:2], -rotation2(raw[2])[:, 0], robot.obstacle_half_width)):
            robot.stop()
            return None
        robot.cmd_vel(-.10, 0., 0.)
        clock.sleep(.05)
    robot.stop()
    grid.observe([pose[:2]+axes@np.array([.45, y]) for y in (-.15, 0., .15)], start+8.)
    return True


def follow_path(robot, goal, yaw, timeout, tolerance, clock, door_exit=None):
    """Follow one A* path while it remains safe. M4 may request a general retry."""
    grid = robot._grid
    course = robot.course_only
    # Only the survey has a corridor boundary. Ordinary routes can continue
    # to any destination once the robot is clear of the room.
    departure = door_exit or (DoorExit(DOOR_CENTRES) if not course and goal[0] <= 17.52 else None)
    margin = DoorRecovery()
    crossing = None
    end = clock.monotonic()+timeout
    generation = robot.respawns
    last_motion = clock.monotonic()
    best = math.inf
    turn_reference = None
    recoveries = 0
    steer = Steering()
    path = occupied = None
    previous_scan = None
    aligned_since = blocked_since = waiting_since = None
    orienting = False

    while clock.monotonic() < end:
        now = clock.monotonic()
        raw = robot.position()
        if robot.respawns != generation:
            # Do not keep an old path or obstacles across a randomized layout.
            grid.obstacles.clear()
            if door_exit or robot.MISSION in (3, 4, 6):
                return False
            generation = robot.respawns
            departure = None
            margin = DoorRecovery()
            crossing = None
            path = occupied = None
            best, last_motion = math.inf, now
            orienting = False
            raw = None
        data = robot._localization or {}
        limit = sensor_limit(data, now-robot._localization_wall)
        if raw is None or not limit:
            robot.stop()
            steer = Steering()
            aligned_since = None
            clock.sleep(.05)
            continue
        pose = np.asarray(raw, float)
        xy = pose[:2]
        if door_exit and not door_exit.in_corridor(xy):
            return None
        distance = float(np.linalg.norm(goal-xy))
        stamp = data.get('scan_time')
        if distance < best-.05:
            best, last_motion = distance, now
            turn_reference = None
        elif turn_reference is not None and stamp is not None:
            # Keep the original path heading fixed. A replan, repeated scan or
            # oscillation cannot earn the same angular progress a second time.
            heading, remaining, previous = turn_reference
            if stamp > previous:
                error = abs(wrap(heading-pose[2]))
                if now-robot._localization_wall < .38 and error < remaining-math.radians(15):
                    remaining, last_motion = error, now
                turn_reference = heading, remaining, stamp
        # Allow a little drift on the last step. Only count continuous rest.
        stop_distance = min(.11, tolerance) if path is not None and yaw is not None else tolerance
        if distance <= stop_distance or (orienting and distance <= max(.20, min(.23, 2*tolerance))):
            orienting = True
            error = 0. if yaw is None else wrap(yaw-pose[2])
            rate = .35 if course else min(.58, .25+.72*limit)
            turn = steer.yaw_rate(error, rate, aligning=True)
            if turn:
                aligned_since = None
                robot.cmd_vel(0., 0., turn)
            else:
                robot.stop()
                if aligned_since is None:
                    aligned_since = now
                if now-aligned_since >= .60 and robot._localization_wall > aligned_since:
                    return True
            clock.sleep(.05)
            continue
        if orienting:
            steer = Steering()
        orienting, aligned_since = False, None
        if door_exit and now-last_motion > 10.:
            return None
        if now-last_motion > 30.:
            robot.log(f'[navigation] no progress near {pose.round(3).tolist()}')
            return False

        obstacles = np.asarray(data.get('obstacles', []), float).reshape(-1, 2)
        scan = data.get('scan_time', robot._localization_wall)
        refreshed = occupied is None or scan != previous_scan
        if refreshed:
            grid.observe(obstacles, now)
            occupied, clearance = grid.costmap(now, course_only=course)
            previous_scan = scan

        step = margin.command(robot, pose, clearance, obstacles, now) if not course else None
        if step is not None:
            # This short segment was checked outward from the inflated cell.
            # Never feed the exception to normal A*, waypoint or turn checks.
            if departure:
                departure.cancel()
            path = blocked_since = waiting_since = turn_reference = None
            steer = Steering()
            if (not any(step) or robot.respawns != generation
                    or clock.monotonic()-robot._localization_wall > .30):
                robot.stop()
            else:
                robot.cmd_vel(*step)
            clock.sleep(.05)
            continue
        # At the north opening keep the lookahead centred until the entire
        # body is in the corridor. A diagonal shortcut here clips the jamb.
        if not course and goal[1] <= 20.55:
            if crossing is None and xy[1] >= 20.90 and 13. < xy[0] < 18.:
                crossing = np.array([sum(NORTH_OPENING)/2., 20.23])
                path = None
                robot.log('[navigation] centre through north opening')
            elif crossing is not None and xy[1] <= 20.48:
                crossing = path = None
                robot.log(f'[navigation] north opening cleared xy={xy.round(3).tolist()}')
        waypoint = goal if crossing is None else crossing
        cmd = departure.command(robot, pose, goal, occupied, now) if departure else None
        if cmd == (0., 0., 0.):
            # Finish reversing before rotating between door jambs.
            robot.stop()
            clock.sleep(.15)
            continue
        if cmd is None:
            if path is not None:
                offsets = np.linalg.norm(path-xy, axis=1)
                near = int(offsets.argmin())
                if offsets[near] > .38:
                    path = None
            if path is None:
                robot.stop()
                steer = Steering()
                planned = grid.plan(xy, waypoint, now, course_only=course)
                if not planned:
                    if waiting_since is None:
                        waiting_since = now
                        robot.log('[navigation] no path, waiting for a fresh scan')
                    if door_exit and now-waiting_since > 4.5:
                        return None
                    if now-last_motion > 25.:
                        return False
                    clock.sleep(.30)
                    continue
                waiting_since = None
                path, near = np.asarray(planned), 0
                if clock.monotonic()-now > .12:
                    continue
            if refreshed and not course:
                shorter = shorten_detour(grid, occupied, clearance, path, near, xy, waypoint)
                if shorter is not None:
                    robot.log('[navigation] shorter clear segment found')
                    path, near = shorter, 0
            ahead = preview(grid, occupied, clearance, path, near, xy, waypoint, course)
            if ahead is not None:
                target, space, last = ahead
                final_yaw = yaw if last and crossing is None else None
                cmd = steer.command(pose, target, distance, final_yaw,
                                    space, min(robot.navigation_speed, limit), now, course)
                if (turn_reference is None and not door_exit and robot.MISSION in (3, 6)
                        and stamp is not None and now-robot._localization_wall < .38
                        and math.hypot(*cmd[:2]) < .01 and abs(cmd[2]) > .25):
                    heading = math.atan2(target[1]-xy[1], target[0]-xy[0])
                    turn_reference = heading, abs(wrap(heading-pose[2])), stamp
                if (now-last_motion > 12. and cmd[0] > .10 and abs(cmd[2]) < .4
                        and recoveries < 2 and end-now > 2.3 and not course):
                    backed = recover(robot, pose, clearance, clock)
                    if backed is not False:
                        # Even an aborted reverse invalidates the old forward command.
                        recoveries += 1
                        if backed:
                            best, last_motion = math.inf, clock.monotonic()
                        path = occupied = None
                        continue
        if cmd is not None:
            velocity = rotation2(pose[2])@np.asarray(cmd[:2])
            if (obstructed(obstacles, xy, velocity, robot.obstacle_half_width)
                    or (np.linalg.norm(velocity) > .01 and
                        not segment_clear(occupied, grid, xy, xy+.65*velocity))):
                cmd = None
        if cmd is None:
            robot.stop()
            steer = Steering()
            if blocked_since is None:
                blocked_since = now
            if now-blocked_since > .42:
                path = blocked_since = None
                if departure:
                    departure.cancel()
            clock.sleep(.05)
            continue
        blocked_since = None
        max_age = .30 if departure and departure.door is not None else STALE
        if robot.respawns != generation or clock.monotonic()-robot._localization_wall >= max_age:
            robot.stop()
            clock.sleep(.05)
            continue
        robot.cmd_vel(*cmd)
        clock.sleep(.05)
    robot.log(f'[navigation] timeout at {robot.position()}, goal={goal.tolist()} yaw={yaw}')
    return False
