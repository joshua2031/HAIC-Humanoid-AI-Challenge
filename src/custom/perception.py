"""RGB-D perception shared by the cone and soccer missions.

Only public camera, depth, CameraInfo and estimated TF messages are consumed.
All geometry below is also usable without ROS for offline validation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import yaml


@dataclass(frozen=True)
class Detection:
    label: str
    pixel: tuple[float, float]
    bbox: tuple[int, int, int, int]
    area: float
    confidence: float


@dataclass
class RGBDFrame:
    rgb: np.ndarray
    depth: np.ndarray
    intrinsic: np.ndarray
    optical_frame: str
    stamp: Any
    floor_plane: np.ndarray | None = None


@dataclass(frozen=True)
class WorldDetection:
    detection: Detection
    xyz: tuple[float, float, float]


def decode_image(message) -> np.ndarray:
    """Respect ROS Image row padding and endianness without cv_bridge."""
    channels, kind = {
        "rgb8": (3, np.dtype("u1")), "bgr8": (3, np.dtype("u1")),
        "rgba8": (4, np.dtype("u1")), "bgra8": (4, np.dtype("u1")),
        "mono8": (1, np.dtype("u1")),
        "32FC1": (1, np.dtype(">f4" if message.is_bigendian else "<f4")),
        "16UC1": (1, np.dtype(">u2" if message.is_bigendian else "<u2")),
    }.get(message.encoding, (None, None))
    if channels is None:
        raise ValueError(f"unsupported image encoding {message.encoding!r}")
    row_bytes = int(message.width) * channels * kind.itemsize
    step = int(message.step)
    data = np.frombuffer(bytes(message.data), dtype=np.uint8)
    if step < row_bytes or data.size < int(message.height) * step:
        raise ValueError("truncated ROS image or invalid row stride")
    packed = data[:int(message.height) * step].reshape(int(message.height), step)[:, :row_bytes]
    value = packed.copy().view(kind).reshape(int(message.height), int(message.width), channels)
    if channels == 1:
        value = value[:, :, 0]
    elif message.encoding.startswith("bgr"):
        value = value[:, :, [2, 1, 0]]
    elif channels == 4:
        value = value[:, :, :3]
    if message.encoding == "16UC1":
        value = value.astype(np.float32) * 0.001
    return value.copy()


def quaternion_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    norm = math.sqrt(x*x + y*y + z*z + w*w)
    if norm < 1e-12:
        raise ValueError("invalid zero quaternion")
    x, y, z, w = x/norm, y/norm, z/norm, w/norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def pixel_to_camera(pixel, depth: np.ndarray, intrinsic: np.ndarray,
                    radius: int = 3) -> np.ndarray | None:
    u, v = (float(value) for value in pixel)
    ix, iy = int(round(u)), int(round(v))
    height, width = depth.shape
    if not (0 <= ix < width and 0 <= iy < height):
        return None
    patch = depth[max(0, iy-radius):min(height, iy+radius+1),
                  max(0, ix-radius):min(width, ix+radius+1)]
    valid = patch[np.isfinite(patch) & (patch > 0.08) & (patch < 15.0)]
    if valid.size < 3:
        return None
    z = float(np.median(valid))
    fx, fy, cx, cy = intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]
    if min(fx, fy) <= 0:
        return None
    return np.asarray([(u-cx)*z/fx, (v-cy)*z/fy, z], dtype=float)


def cone_detections(rgb: np.ndarray, color: str, foreground: np.ndarray | None = None) -> list[Detection]:
    """Colour identifies cones; spatial validation is performed after projection."""
    ranges = {"orange": ((0, 75, 45), (27, 255, 255)),
              "green": ((32, 65, 40), (88, 255, 255)),
              "blue": ((90, 65, 35), (137, 255, 255))}
    if color not in ranges:
        raise ValueError("cone colour must be green, blue or orange")
    hsv = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    low, high = ranges[color]
    mask = cv2.inRange(hsv, np.array(low, np.uint8), np.array(high, np.uint8))
    if foreground is not None:
        mask[~foreground] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        x, y, width, height = cv2.boundingRect(contour)
        if area < 18 or not 0.65 <= height/max(width, 1) <= 5.0:
            continue
        # Upper/middle body avoids the black cone base and floor at its tip.
        moment = cv2.moments(contour)
        u = moment["m10"] / max(moment["m00"], 1e-9)
        v = moment["m01"] / max(moment["m00"], 1e-9)
        found.append(Detection(color, (u, v), (x, y, width, height), area,
                               min(1.0, area/250.0)))
    return sorted(found, key=lambda detection: -detection.area)


def ball_detections(rgb: np.ndarray, foreground: np.ndarray | None = None) -> list[Detection]:
    """Find neutral round balls, separating the floor marker with depth when present."""
    hsv = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    bright = cv2.inRange(hsv, np.array((0, 0, 95), np.uint8), np.array((180, 88, 255), np.uint8))
    if foreground is None:
        mask = bright
    else:
        # Segment the whole 3D sphere, including black panels and shaded white
        # panels. Colour-only segmentation loses those panels in real rendering.
        mask = np.asarray(foreground, dtype=np.uint8)*255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    max_width = min(210, rgb.shape[1] * 0.4)
    for contour in contours:
        area = float(cv2.contourArea(contour))
        x, y, width, height = cv2.boundingRect(contour)
        perimeter = float(cv2.arcLength(contour, True))
        circularity = 4*math.pi*area / max(perimeter*perimeter, 1.0)
        if not (6 <= width <= max_width and 6 <= height <= max_width):
            continue
        clipped = (foreground is not None and (x <= 1 or y <= 1
                   or x+width >= rgb.shape[1]-1 or y+height >= rgb.shape[0]-1))
        aspect_ok = (.22 <= width/height <= 3.3) if clipped else (.65 <= width/height <= 1.5)
        if not aspect_ok or circularity < (0.20 if clipped else 0.30) or area < 15:
            continue
        if area/(width*height) < 0.25:
            continue
        if foreground is not None:
            component = np.zeros((height, width), dtype=np.uint8)
            cv2.drawContours(component, [contour-np.array([[[x, y]]])], -1, 255, -1)
            pixels = hsv[y:y+height, x:x+width][component > 0]
            if (np.mean(pixels[:, 1] < 100) < .60
                    or np.mean((pixels[:, 1] < 100) & (pixels[:, 2] > 70)) < .12):
                continue
        confidence = min(1.0, circularity) * min(1.0, area/80.0) * (0.55 if clipped else 1.0)
        found.append(Detection("ball", (x+(width-1)/2, y+(height-1)/2),
                               (x, y, width, height), area, confidence))
    return sorted(found, key=lambda detection: -detection.confidence)


def ball_size_consistent(frame: RGBDFrame, detection: Detection) -> bool:
    """Use the public 22cm diameter to reject truncated white goal posts.

    A clipped axis cannot measure diameter, so check the other complete axis.
    Corner slivers provide no reliable full-axis measurement and are rejected.
    """
    x,y,w,h = detection.bbox
    height,width = frame.depth.shape
    lr = x <= 1 or x+w >= width-1
    tb = y <= 1 or y+h >= height-1
    if lr and tb:
        return False
    point = pixel_to_camera(detection.pixel,frame.depth,frame.intrinsic,1)
    if point is None:
        return False
    diameter_x = w*point[2]/frame.intrinsic[0,0]
    diameter_y = h*point[2]/frame.intrinsic[1,1]
    return (lr or .15 <= diameter_x <= .34) and (tb or .11 <= diameter_y <= .32)


def floor_relative_height(depth: np.ndarray, intrinsic: np.ndarray,
                          map_from_optical: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit the observed floor, then measure object height above it.

    RANSAC uses depth pixels near the gravity-aligned ground plane. Fitting the
    plane absorbs nominal pelvis-height and small attitude-estimation errors.
    The floor colour is irrelevant, so a blue cone stays separate from a blue
    pitch and the ball stays separate from the white floor marker below it.
    """
    height, width = depth.shape
    vv, uu = np.indices((height, width))
    z = np.asarray(depth, dtype=float)
    optical = np.stack([(uu-intrinsic[0, 2])*z/intrinsic[0, 0],
                        (vv-intrinsic[1, 2])*z/intrinsic[1, 1], z], axis=-1)
    world = optical @ map_from_optical[:3, :3].T + map_from_optical[:3, 3]
    valid = np.isfinite(world).all(axis=-1) & (z > .08) & (z < 15)
    region = world[height//2::5, ::5]
    points = region[np.isfinite(region).all(axis=-1) & (np.abs(region[..., 2]) < .45)]
    if len(points) > 1300:
        points = points[::max(1, len(points)//1300)]
    plane = np.array([0., 0., 0.])
    if len(points) >= 40:
        centre = points[:, :2].mean(axis=0)
        design = np.column_stack([points[:, :2]-centre, np.ones(len(points))])
        best = None
        generator = np.random.default_rng(17)
        for _ in range(32):
            subset = generator.choice(len(points), 3, replace=False)
            if abs(np.linalg.det(design[subset])) < .005:
                continue
            candidate = np.linalg.solve(design[subset], points[subset, 2])
            if np.linalg.norm(candidate[:2]) > .25:
                continue
            residual = np.abs(design@candidate-points[:, 2])
            inside = residual < .025
            if best is None or int(inside.sum()) > int(best.sum()):
                best = inside
        if best is not None and best.sum() >= 30:
            candidate = np.linalg.lstsq(design[best], points[best, 2], rcond=None)[0]
            plane = np.array([candidate[0], candidate[1], candidate[2]-candidate[:2]@centre])
    heights = world[..., 2] - (world[..., 0]*plane[0]+world[..., 1]*plane[1]+plane[2])
    heights[~valid] = np.nan
    return heights, plane


def sensing_retreat_distance(position, heading: float, requested: float = 1.0,
                             bounds=(6.0, 12.4, 2.0, 9.9)) -> float:
    """Largest straight backward sensing retreat whose endpoint stays in field clearance."""
    position = np.asarray(position, dtype=float)[:2]
    backwards = -np.array([math.cos(heading), math.sin(heading)])
    enter, leave = 0.0, max(0.0, min(float(requested), 2.0))
    for coordinate, direction, low, high in zip(position, backwards,
                                                (bounds[0], bounds[2]), (bounds[1], bounds[3])):
        if abs(direction) < 1e-9:
            if coordinate < low or coordinate > high:
                return 0.0
            continue
        first, last = sorted(((low-coordinate)/direction, (high-coordinate)/direction))
        enter, leave = max(enter, first), min(leave, last)
    return max(0.0, leave) if leave >= max(enter, .10) else 0.0


def correct_camera_mount(transform: np.ndarray, pitch_deg: float, nominal_deg: float = 15.0) -> np.ndarray:
    """Account for allowed custom pitch changes absent from organiser's static URDF.

    Optical +X is right, +Y down, +Z forward. Negative rotation about optical
    X pitches the viewing direction down. The camera origin is unchanged.
    """
    angle = math.radians(float(pitch_deg)-float(nominal_deg))
    c, s = math.cos(angle), math.sin(angle)
    correction = np.array([[1.,0.,0.],[0.,c,s],[0.,-s,c]])
    value = np.asarray(transform,float).copy()
    value[:3,:3] = value[:3,:3]@correction
    return value


class RGBDPerception:
    max_rgbd_skew = .2
    poll_interval = .04

    def __init__(self, mission):
        self.mission = mission
        self._buffer = mission._tf()
        self._last_stamp = None
        self._debug_count = 0
        config = yaml.safe_load((Path(__file__).resolve().parent/"robot.yaml").read_text())
        self.camera_pitch = float(config["sensors"]["g1"]["camera"]["pitch_deg"])

    def frame(self, timeout: float = 4.0, *, fresh: bool = False) -> RGBDFrame | None:
        from sensor_msgs.msg import CameraInfo, Image
        from rosgraph_msgs.msg import Clock
        end = time.monotonic() + max(0.0, timeout)
        while time.monotonic() < end:
            rgb = self.mission.latest("/camera/color/image_raw", Image, timeout=min(0.4, timeout))
            depth = self.mission.latest("/camera/depth/image_raw", Image, timeout=min(0.4, timeout))
            info = self.mission.latest("/camera/camera_info", CameraInfo, timeout=min(0.4, timeout))
            if rgb is not None and depth is not None and info is not None:
                rgb_t = rgb.header.stamp.sec + rgb.header.stamp.nanosec*1e-9
                depth_t = depth.header.stamp.sec + depth.header.stamp.nanosec*1e-9
                stamp = (rgb.header.stamp.sec, rgb.header.stamp.nanosec)
                clock = self.mission.latest("/clock", Clock, timeout=0.15)
                simulation_now = (clock.clock.sec + clock.clock.nanosec*1e-9) if clock is not None else rgb_t
                recent = -0.2 <= simulation_now-rgb_t <= 1.0
                if (recent and abs(rgb_t-depth_t) <= self.max_rgbd_skew
                        and (not fresh or stamp != self._last_stamp)):
                    image, distance = decode_image(rgb), decode_image(depth)
                    if image.shape[:2] == distance.shape:
                        self._last_stamp = stamp
                        return RGBDFrame(image, distance, np.asarray(info.k).reshape(3, 3),
                                         info.header.frame_id, rgb.header.stamp)
            time.sleep(self.poll_interval)
        return None

    def _transform(self, frame: RGBDFrame) -> np.ndarray | None:
        from rclpy.duration import Duration
        from rclpy.time import Time
        try:
            transform = self._buffer.lookup_transform(
                "map", frame.optical_frame, Time.from_msg(frame.stamp),
                timeout=Duration(seconds=0.15)).transform
        except Exception:
            try:
                transform = self._buffer.lookup_transform(
                    "map", frame.optical_frame, Time(), timeout=Duration(seconds=0.10)).transform
            except Exception:
                return None
        q, t = transform.rotation, transform.translation
        matrix = np.eye(4)
        matrix[:3, :3] = quaternion_matrix(q.x, q.y, q.z, q.w)
        matrix[:3, 3] = [t.x, t.y, t.z]
        return correct_camera_mount(matrix,self.camera_pitch)

    def world(self, frame: RGBDFrame, detection: Detection,
              transform: np.ndarray | None = None) -> WorldDetection | None:
        radius = max(1, min(4, min(detection.bbox[2:])//6))
        point = pixel_to_camera(detection.pixel, frame.depth, frame.intrinsic, radius)
        if point is None:
            return None
        if detection.label == "ball":
            point += point / max(np.linalg.norm(point), 1e-9) * 0.07
        transform = self._transform(frame) if transform is None else transform
        if transform is None:
            return None
        xyz = transform[:3, :3] @ point + transform[:3, 3]
        if not np.all(np.isfinite(xyz)):
            return None
        return WorldDetection(detection, tuple(float(value) for value in xyz))

    def cones(self, color: str, timeout: float = 3.0) -> list[WorldDetection]:
        frame = self.frame(timeout, fresh=True)
        if frame is None:
            return []
        transform = self._transform(frame)
        if transform is None:
            return []
        heights, frame.floor_plane = floor_relative_height(frame.depth, frame.intrinsic, transform)
        foreground = (heights > .10) & (heights < 1.0)
        candidates = cone_detections(frame.rgb, color, foreground)
        if os.environ.get("HAIC_HEADS_URL") and candidates:
            from custom.linear_views import confirm
            candidates = confirm(frame.rgb, candidates, color)
        found = [self.world(frame, detection, transform) for detection in candidates]
        return [item for item in found if item is not None
                and 13.2 <= item.xyz[0] <= 17.8 and 23.7 <= item.xyz[1] <= 25.5]

    def ball(self, expected=None, timeout: float = 2.0) -> WorldDetection | None:
        frame = self.frame(timeout, fresh=True)
        if frame is None:
            return None
        transform = self._transform(frame)
        if transform is None:
            return None
        heights, frame.floor_plane = floor_relative_height(frame.depth, frame.intrinsic, transform)
        foreground = (heights > .035) & (heights < .40)
        detections = [d for d in ball_detections(frame.rgb, foreground) if ball_size_consistent(frame,d)]
        found = [self.world(frame, detection, transform) for detection in detections]
        debug = os.environ.get("HAIC_DIAGNOSTICS_DIR")
        if debug:
            from PIL import Image as PILImage
            directory = Path(debug)/"ball_frames"
            directory.mkdir(parents=True, exist_ok=True)
            slot = self._debug_count % 90
            self._debug_count += 1
            stem = directory/f"frame_{slot:03d}"
            PILImage.fromarray(frame.rgb).save(str(stem)+".png")
            np.savez_compressed(str(stem)+".npz", depth=frame.depth, intrinsic=frame.intrinsic,
                                transform=transform, heights=heights)
            metadata = {"time": frame.stamp.sec+frame.stamp.nanosec*1e-9,
                        "sequence":self._debug_count,"g1_camera_pitch_deg":self.camera_pitch,"floor_plane":frame.floor_plane.tolist(),
                        "pose":self.mission.position(),
                        "candidates":[{"pixel":d.pixel,"bbox":d.bbox,"confidence":d.confidence,
                                       "xyz":None if item is None else item.xyz}
                                      for d,item in zip(detections,found)]}
            Path(str(stem)+".json").write_text(json.dumps(metadata))
        found = [item for item in found if item is not None
                 and 5.9 <= item.xyz[0] <= 12.7 and 0.45 <= item.xyz[1] <= 9.9
                 and .025 <= item.xyz[2]-float(np.dot(frame.floor_plane, [*item.xyz[:2], 1])) <= .38]
        if expected is not None:
            # A foot contact can send the ball across most of the pitch. The
            # previous observation is a soft association prior, never a gate
            # that could permanently hide a successfully kicked ball.
            found.sort(key=lambda item: -item.detection.confidence
                       + .04*min(6.0, math.dist(item.xyz[:2], expected[:2])))
        else:
            found.sort(key=lambda item: -item.detection.confidence)
        return found[0] if found else None

