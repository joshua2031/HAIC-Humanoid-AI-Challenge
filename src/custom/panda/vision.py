"""Calibrated camera-only task pose estimates in the Panda base frame.

Known table height, camera mounting and object dimensions are public geometry.
Object positions are always measured from the current RGB frame. No scenario,
scene layout, simulator object state or ground-truth topic is consulted.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
import yaml
from .kinematics import transform


@dataclass
class TaskObservation:
    pencil: np.ndarray
    axis_xy: np.ndarray
    holder: np.ndarray
    confidence: float


class TableCamera:
    def __init__(self, spec=None) -> None:
        if spec is None:
            config = Path(__file__).resolve().parents[1] / "robot.yaml"
            spec = yaml.safe_load(config.read_text())["sensors"]["panda"]["agentview"]
        self.camera = transform(spec["pos"], spec["quat"])
        self.fovy = float(spec["fovy"])
        self.x_bounds = (.20, .85)
        self.y_bounds = (-.45, .45)
        self.size = 600

    def project(self, points, shape) -> np.ndarray:
        h, w = shape[:2]
        p = np.atleast_2d(points)
        camera = (p - self.camera[:3, 3]) @ self.camera[:3, :3]
        f = .5 * h / np.tan(np.deg2rad(self.fovy) / 2)
        depth = -camera[:, 2]
        if np.any(depth <= .01):
            raise ValueError("Workspace lies behind the configured Panda camera")
        return np.column_stack((f * camera[:, 0] / depth + (w - 1) / 2,
                                -f * camera[:, 1] / depth + (h - 1) / 2))

    def pixel_to_base(self, pixel, shape, z=.0151) -> np.ndarray:
        h, w = shape[:2]
        f = .5 * h / np.tan(np.deg2rad(self.fovy) / 2)
        ray = self.camera[:3, :3] @ np.array([(pixel[0] - (w - 1) / 2) / f,
                                           -(pixel[1] - (h - 1) / 2) / f, -1.])
        if abs(ray[2]) < 1e-8:
            raise ValueError("Camera ray is parallel to the task plane")
        t = (z - self.camera[2, 3]) / ray[2]
        if t <= 0:
            raise ValueError("Task plane is behind the camera")
        return self.camera[:3, 3] + t * ray

    def rectified(self, rgb, z) -> np.ndarray:
        x0, x1 = self.x_bounds
        y0, y1 = self.y_bounds
        corners = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
        src = self.project(corners, rgb.shape).astype(np.float32)
        dst = np.array([[0, 0], [self.size - 1, 0], [self.size - 1, self.size - 1],
                        [0, self.size - 1]], np.float32)
        matrix = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(rgb, matrix, (self.size, self.size))

    def plane_point(self, point, z) -> np.ndarray:
        uv = np.asarray(point) / (self.size - 1)
        return np.array([self.x_bounds[0] + uv[0] * np.ptp(self.x_bounds),
                         self.y_bounds[0] + uv[1] * np.ptp(self.y_bounds), z])

    def _pencil(self, rgb):
        frame = self.rectified(rgb, .0151)
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        mask = ((hsv[:, :, 0] >= 18) & (hsv[:, :, 0] < 38) &
                # The supplied pencil paint is substantially more saturated
                # than the wooden desk, including under a cast shadow.
                (hsv[:, :, 1] > 175) & (hsv[:, :, 2] > 60)).astype(np.uint8) * 255
        # A thin diagnostic axis can cross the actual pencil and connect both
        # into one contour. Remove that stroke before contour filling/ranking;
        # the calibrated real pencil's painted body is much thicker.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            if len(contour) < 5 or cv2.contourArea(contour) < 25:
                continue
            rect = cv2.minAreaRect(contour)
            # Simulator diagnostic arrows can leave a long, yellow outline in
            # the RGB observation. A pencil's painted shaft is a filled body;
            # the thin outline must not outrank it just because it is longer.
            rectangle_area = float(rect[1][0] * rect[1][1])
            if rectangle_area <= 0 or cv2.contourArea(contour) / rectangle_area < .55:
                continue
            corners = np.array([self.plane_point(p, .0151)[:2] for p in cv2.boxPoints(rect)])
            sides = np.roll(corners, -1, axis=0) - corners
            lengths = np.linalg.norm(sides, axis=1)
            long, short = float(lengths.max()), float(lengths.min())
            if not (.12 < long < .35 and .004 < short < .065 and long / short > 3):
                continue
            centre = self.plane_point(rect[0], .0151)
            if not .25 < np.linalg.norm(centre[:2]) < .80:
                continue
            axis = sides[int(np.argmax(lengths))] / long
            score = min(1., long / .25) * min(1., long / short / 7)
            candidates.append((score, centre, axis))
        if not candidates:
            return None
        score, centre, axis = max(candidates, key=lambda x: x[0])
        # The yellow painted section is not centred on the collision capsule.
        # Its red eraser is a much less ambiguous axial reference. Calibrate
        # the known visual eraser-to-physical-centre offset (14.6cm), while
        # retaining the yellow shaft's transverse line estimate.
        red = (((hsv[:, :, 0] < 9) | (hsv[:, :, 0] > 170)) &
               (hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 50)).astype(np.uint8) * 255
        erasers = []
        for contour in cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            moments = cv2.moments(contour)
            if not 3 < moments["m00"] < 1500:
                continue
            point = self.plane_point([moments["m10"] / moments["m00"],
                                      moments["m01"] / moments["m00"]], .0151)
            offset = point[:2] - centre[:2]
            along = float(offset @ axis)
            across = abs(float(offset[0] * axis[1] - offset[1] * axis[0]))
            if .09 < abs(along) < .19 and across < .025:
                erasers.append((abs(abs(along) - .14) + across, along))
        if erasers:
            along = min(erasers)[1]
            centre[:2] += axis * (along - np.sign(along) * .146)
            axis = axis * np.sign(along)  # Point toward the visible red eraser.
        return score, centre, axis

    def _holder(self, rgb):
        frame = self.rectified(rgb, .15)
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        candidates = []
        # Search the opening first; use the neutral rim when its interior is lit.
        for limit, bonus in ((90, .15), (165, 0.)):
            # The supplied graphite material has a slight blue tint. Plain
            # neutral/dark thresholding also finds floor patches outside the
            # desk in the full arena, so retain this observed material cue.
            mask = ((hsv[:, :, 0] > 85) & (hsv[:, :, 0] < 130) &
                    (hsv[:, :, 1] > 12) & (hsv[:, :, 1] < 85) & (hsv[:, :, 2] > 12) &
                    (hsv[:, :, 2] < limit)).astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv2.contourArea(contour) < 80:
                    continue
                metric = np.array([self.plane_point(p[0], .15)[:2] for p in contour], np.float32)
                rect = cv2.minAreaRect(metric)
                corners = cv2.boxPoints(rect)
                edges = np.roll(corners, -1, axis=0) - corners
                lengths = np.linalg.norm(edges, axis=1)
                long, short = float(lengths.max()), float(lengths.min())
                if not (.055 < short < .18 and .065 < long < .34 and long / short < 3.):
                    continue
                centre = np.array([*rect[0], .15])
                if long / short > 1.65:
                    # In the rim-plane warp the visible vertical sidewall is
                    # stretched toward the camera. Its far edge belongs to
                    # the rim. Recover the centre from that edge and the known
                    # 13cm outer size, instead of using the sidewall centroid.
                    toward = edges[int(np.argmax(lengths))] / long
                    if toward @ (self.camera[:2, 3] - centre[:2]) < 0:
                        toward = -toward
                    centre[:2] += toward * (-long / 2 + .065)
                    score = .75 * np.exp(-abs(short - .13) / .04)
                else:
                    score = np.exp(-abs(long - .12) / .055) * short / long + bonus
                if not .34 < np.linalg.norm(centre[:2]) < .80:
                    continue
                candidates.append((float(score), centre))
        return max(candidates, key=lambda x: x[0]) if candidates else None

    def detect(self, rgb) -> TaskObservation | None:
        if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
            return None
        pencil, holder = self._pencil(rgb), self._holder(rgb)
        if pencil is None or holder is None:
            return None
        if np.linalg.norm(pencil[1][:2] - holder[1][:2]) < .15:
            return None
        return TaskObservation(pencil[1], pencil[2], holder[1], min(pencil[0], holder[0]))
