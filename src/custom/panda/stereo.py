"""Held-pencil triangulation from RGB and measured arm joints only."""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import yaml
from .kinematics import forward, transform
from .vision import TableCamera


def cameras(joints):
    config = Path(__file__).resolve().parents[1] / "robot.yaml"
    specs = yaml.safe_load(config.read_text())["sensors"]["panda"]
    fixed = TableCamera(specs['agentview'])
    wrist = TableCamera(specs['wrist'])
    hand = forward(joints) @ np.linalg.inv(transform((0, 0, .097))) @ np.linalg.inv(
        transform(quat=(.707107, 0, 0, -.707107)))
    wrist.camera = hand @ wrist.camera
    return fixed, wrist


def ray(camera, pixel, shape):
    h, w = shape[:2]
    f = .5 * h / np.tan(np.deg2rad(camera.fovy) / 2)
    result = camera.camera[:3, :3] @ np.array([
        (pixel[0] - (w - 1) / 2) / f,
        -(pixel[1] - (h - 1) / 2) / f, -1.])
    return result / np.linalg.norm(result)


def shaft_pixels(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = ((hsv[:, :, 0] >= 18) & (hsv[:, :, 0] < 38) &
            (hsv[:, :, 1] > 175) & (hsv[:, :, 2] > 60)).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates = []
    for contour in contours:
        if len(contour) < 8 or cv2.contourArea(contour) < 15:
            continue
        box = cv2.minAreaRect(contour)
        short, long = sorted(box[1])
        if short < 1 or long < 12 or long / short < 2.5:
            continue
        if cv2.contourArea(contour) / (short * long) < .55:
            continue
        candidates.append((long * long / short, contour[:, 0, :].astype(float)))
    if not candidates:
        raise ValueError('No filled pencil shaft in camera image')
    points = max(candidates, key=lambda pair: pair[0])[1]
    centre = points.mean(axis=0)
    _, _, vectors = np.linalg.svd(points - centre, full_matrices=False)
    axis = vectors[0]
    along = (points - centre) @ axis
    return centre + np.percentile(along, 2) * axis, centre + np.percentile(along, 98) * axis


def observe_endcap(first, second, joints):
    """Use the wrist-visible red end cap and the external shaft centreline.

    The wrist often looks directly into the eraser, hiding the yellow shaft.
    Its end-cap centre ray intersects the external shaft's calibrated plane.
    Together with the measured grasp location this determines the 3-D axis.
    """
    fixed, wrist = cameras(joints)
    line = shaft_pixels(first)
    normal = np.cross(ray(fixed, line[0], first.shape), ray(fixed, line[1], first.shape))
    normal /= np.linalg.norm(normal)
    hsv = cv2.cvtColor(second, cv2.COLOR_RGB2HSV)
    red = (((hsv[:, :, 0] < 9) | (hsv[:, :, 0] > 170)) &
           (hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 40)).astype(np.uint8)
    contours = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        raise ValueError('No eraser end cap visible in wrist camera')
    contour = max(contours, key=cv2.contourArea)
    moment = cv2.moments(contour)
    if moment['m00'] < 25:
        raise ValueError('Wrist eraser observation is too small')
    pixel = [moment['m10'] / moment['m00'], moment['m01'] / moment['m00']]
    direction = ray(wrist, pixel, second.shape)
    denominator = direction @ normal
    if abs(denominator) < .03:
        raise ValueError('Wrist eraser ray is parallel to shaft plane')
    distance = ((fixed.camera[:3, 3] - wrist.camera[:3, 3]) @ normal) / denominator
    eraser = wrist.camera[:3, 3] + distance * direction
    grip = forward(joints)[:3, 3]
    anchor = grip - normal * ((grip - fixed.camera[:3, 3]) @ normal)
    axis = anchor - eraser
    if not .015 < np.linalg.norm(axis) < .13:
        raise ValueError('Eraser triangulation disagrees with near-end grasp')
    axis /= np.linalg.norm(axis)
    if axis[2] > -.4:
        raise ValueError('Held pencil is not hanging toward the desk')
    lengths = []
    for pixel in line:
        direction = ray(fixed, pixel, first.shape)
        st = np.linalg.lstsq(np.column_stack((axis, -direction)),
                              fixed.camera[:3, 3] - anchor, rcond=None)[0]
        if .05 < st[0] < .34:
            lengths.append(float(st[0]))
    if not lengths:
        raise ValueError('Long end of hanging pencil is not visible')
    return axis, max(lengths) + .014, anchor - grip
